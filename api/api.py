import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_qdrant import QdrantVectorStore
from langchain_ollama import ChatOllama
from langchain.chains import RetrievalQA
from qdrant_client import QdrantClient
from langchain_huggingface import HuggingFaceEmbeddings   # ✅ CHANGE 1: added import
from dotenv import load_dotenv

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()

PDF_DIR = os.getenv("PDF_DIR", "data/pdfs")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "senate_docs")
EMBED_MODEL = os.getenv("EMBED_MODEL", "../models/LaBSE")   # ✅ CHANGE 2: aligned with embed.py
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")

# ----------------------------
# Initialize embeddings & vectorstore
# ----------------------------
embeddings = HuggingFaceEmbeddings(   # ✅ CHANGE 3: switched to HuggingFaceEmbeddings
    model_name=EMBED_MODEL,
    model_kwargs={"local_files_only": True}
)

qdrant_client = QdrantClient(url=QDRANT_URL)

vectorstore = QdrantVectorStore(
    client=qdrant_client,
    collection_name=QDRANT_COLLECTION,
    embedding=embeddings   # ✅ CHANGE 4: now uses embeddings directly
)

# ----------------------------
# Initialize LLM (via Ollama)
# ----------------------------
llm = ChatOllama(
    model=OLLAMA_MODEL,
    endpoint="http://host.docker.internal:11434"
)

print(f"✅ Using Ollama model: {OLLAMA_MODEL}")   # ✅ CHANGE 5: added debug print
print(f"✅ Using Embedding model: {EMBED_MODEL}") # ✅ CHANGE 6: added debug print

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    chain_type="stuff",
    return_source_documents=True
)

# ----------------------------
# FastAPI app
# ----------------------------
app = FastAPI(title="Senate Chatbot API", version="2.0")

class QueryRequest(BaseModel):
    query: str

@app.get("/")
def root():
    return {
        "message": "Welcome to the Senate Chatbot API",
        "endpoints": {
            "/health": "Check API health",
            "/ask": "Ask a question to the Senate bot"
        },
        "docs": "/docs"
    }

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "API is running"}

@app.post("/ask")
def ask_question(req: QueryRequest):
    try:
        result = qa_chain.invoke({"query": req.query})

        answer = result["result"]
        sources = []

        if "source_documents" in result:
            for doc in result["source_documents"]:
                sources.append({
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page", "?"),
                    "content": doc.page_content[:300]
                })

        return {
            "answer": answer,
            "sources": sources
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
