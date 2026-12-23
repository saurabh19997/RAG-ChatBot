import os
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

# Example usage
if __name__ == "__main__":
    persist_dir = "faiss_store"
    store = FaissVectorStore(persist_dir)
    faiss_path = os.path.join(persist_dir, "faiss.index")
    meta_path = os.path.join(persist_dir, "metadata.pkl")

    if os.path.exists(faiss_path) and os.path.exists(meta_path):
        store.load()
    else:
        docs = load_all_documents("data")
        store.build_from_documents(docs)

    rag_search = RAGSearch(persist_dir=persist_dir, vectorstore=store)
    query = "What was the Meiji restoration in japana ?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
