import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List
from urllib.parse import urlparse

from dotenv import load_dotenv

from src.data_loader import load_all_documents
from src.search import RAGSearch
from src.vectorstore import FaissVectorStore

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PERSIST_DIR = BASE_DIR / "faiss_store"
STATIC_DIR = BASE_DIR / "static"
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv", ".xlsx", ".docx", ".json"}

_lock = threading.Lock()
_store: FaissVectorStore | None = None
_rag: RAGSearch | None = None


def list_data_files() -> List[str]:
    if not DATA_DIR.exists():
        return []
    files = [
        str(p.relative_to(DATA_DIR)).replace("\\", "/")
        for p in sorted(DATA_DIR.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files


def init_backend() -> None:
    global _store, _rag
    store = FaissVectorStore(str(PERSIST_DIR))
    faiss_path = PERSIST_DIR / "faiss.index"
    meta_path = PERSIST_DIR / "metadata.pkl"

    if faiss_path.exists() and meta_path.exists():
        store.load()
    else:
        docs = load_all_documents(str(DATA_DIR))
        store.build_from_documents(docs)

    rag = RAGSearch(persist_dir=str(PERSIST_DIR), vectorstore=store)
    _store = store
    _rag = rag


def rebuild_index() -> int:
    global _store, _rag
    with _lock:
        docs = load_all_documents(str(DATA_DIR))
        if _store is None:
            _store = FaissVectorStore(str(PERSIST_DIR))
        _store.index = None
        _store.metadata = []
        _store.build_from_documents(docs)
        if _rag is not None:
            _rag.vectorstore = _store
        return int(_store.index.ntotal) if _store.index is not None else 0


def get_status() -> dict:
    llm_model = None
    has_llm = False
    if _rag is not None and _rag.llm is not None:
        has_llm = True
        llm_model = getattr(_rag.llm, "model_name", None) or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    vector_count = int(_store.index.ntotal) if (_store is not None and _store.index is not None) else 0
    return {
        "has_llm": has_llm,
        "model": llm_model,
        "vectors": vector_count,
        "documents": list_data_files(),
    }


class ChatHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        print(f"[HTTP] {self.address_string()} - {format % args}")

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self._send_json(404, {"error": "Not found"})
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            return
        if parsed.path == "/api/status":
            self._send_json(200, get_status())
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/chat":
            self._handle_chat()
            return
        if parsed.path == "/api/reindex":
            self._handle_reindex()
            return
        self._send_json(404, {"error": "Not found"})

    def _handle_chat(self) -> None:
        try:
            data = self._read_json()
        except Exception:
            self._send_json(400, {"error": "Invalid JSON payload."})
            return

        query = str(data.get("query", "")).strip()
        if not query:
            self._send_json(400, {"error": "Query cannot be empty."})
            return

        try:
            top_k = int(data.get("top_k", 3))
        except (TypeError, ValueError):
            top_k = 3
        top_k = max(1, min(top_k, 10))

        if _rag is None or _store is None:
            self._send_json(503, {"error": "RAG backend is not initialized yet."})
            return

        try:
            with _lock:
                raw_results = _store.query(query, top_k=top_k)
                answer = _rag.search_and_summarize(query, top_k=top_k)
            sources = [
                {
                    "index": r["index"],
                    "distance": round(float(r["distance"]), 4),
                    "text": (r.get("metadata") or {}).get("text", ""),
                }
                for r in raw_results
                if r.get("metadata")
            ]
            self._send_json(
                200,
                {
                    "answer": answer,
                    "sources": sources,
                    "model": getattr(_rag.llm, "model_name", None) if _rag.llm is not None else None,
                    "has_llm": _rag.llm is not None,
                },
            )
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def _handle_reindex(self) -> None:
        try:
            total_vectors = rebuild_index()
            status = get_status()
            status["reindexed"] = True
            status["vectors"] = total_vectors
            self._send_json(200, status)
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def main() -> None:
    print("[INFO] Initializing RAG backend...")
    init_backend()
    server = ThreadingHTTPServer((HOST, PORT), ChatHandler)
    print(f"[INFO] RAG Chat UI running at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
