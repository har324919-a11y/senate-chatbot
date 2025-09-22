# File: scripts/retrieve.py

import os
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

# -----------------------------
# Embeddings (same as embed.py)
# -----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="../models/LaBSE"   # local LaBSE model
)

# -----------------------------
# Qdrant configuration
# -----------------------------
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "senate_docs")

client = QdrantClient(url=QDRANT_URL)

vectorstore = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings
)

# -----------------------------
# SEARCH FUNCTION
# -----------------------------
def search_query(q: str, k: int = 5):
    results = vectorstore.similarity_search_with_score(q, k=k)
    print(f"\nTop {k} results for: {q!r}")
    for i, (doc, score) in enumerate(results, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        snippet = doc.page_content[:200].replace("\n", " ")
        print(f"\n{i}. Score: {score:.4f}")
        print(f"   Source: {src} (page {page})")
        print(f"   Text  : {snippet}...")

# -----------------------------
# MAIN LOOP
# -----------------------------
if __name__ == "__main__":
    print("Retrieval-only mode. Type your question or 'exit' to quit.")
    while True:
        q = input("\nAsk: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        search_query(q, k=5)
