from langchain_qdrant import QdrantVectorStore
from langchain_ollama import ChatOllama
from langchain.chains import RetrievalQA
from qdrant_client import QdrantClient
from langchain_huggingface import HuggingFaceEmbeddings

# -----------------------------
# Embeddings (same as embed.py)
# -----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="../models/LaBSE"   # local LaBSE model
)


# Step 2: Connect to Qdrant

qdrant_client = QdrantClient(url="http://localhost:6333")
collection_name = "senate_docs"

vectorstore = QdrantVectorStore(
    client=qdrant_client,
    collection_name=collection_name,
    embedding=embeddings
)


# Step 3: Setup Ollama LLM + RetrievalQA chain

llm = ChatOllama(
    model="mistral",
    endpoint="http://host.docker.internal:11434"  # Windows
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 10}),
    chain_type="stuff",
    return_source_documents=True
)


# Step 4: Query function

def query_bot(user_query: str):
    result = qa_chain.invoke({"query": user_query})
    return result


# Step 5: Run interactive prompt

if __name__ == "__main__":
    print("Senate ChatBot is ready. Type your question or 'exit' to quit.")
    while True:
        q = input("Ask a question: ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        if not q:
            continue

        result = query_bot(q)
        print("\nAnswer:", result["result"], "\n")

        # Show sources for transparency
        if "source_documents" in result:
            print("Sources:")
            for doc in result["source_documents"]:
                src = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "?")
                snippet = doc.page_content[:150].replace("\n", " ")
                print(f"- {src} (page {page}): {snippet}...")
