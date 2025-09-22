
# File: scripts/embed.py
import os
import json
from langchain.schema import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()
# Paths & config

PDF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/pdfs"))
PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../processed"))
CHUNKS_FILE = os.path.join(PROCESSED_DIR, "chunks.json")
COLLECTION_NAME = "senate_docs"

os.makedirs(PROCESSED_DIR, exist_ok=True)




embeddings = HuggingFaceEmbeddings(
    model_name="../models/LaBSE"   # go up from /scripts to /models
)



# Connect to Qdrant & ensure collection

qdrant_client = QdrantClient(url="http://localhost:6333")

# Create or recreate collection with correct vector size 
qdrant_client.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=768, distance=Distance.COSINE)
)


# Load existing chunks cache

if os.path.exists(CHUNKS_FILE):
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        all_chunks = json.load(f)
else:
    all_chunks = []


# Process PDFs into chunks

def process_pdf(file_path):
    """Load PDF, split into chunks, and return chunk data."""
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(documents)
    return [{"content": c.page_content, "metadata": {**c.metadata, "source": file_path}} for c in chunks]


# Update Qdrant with new docs

def update_qdrant(new_chunks):
    """Store new chunks in Qdrant (skip duplicates)."""
    vectorstore = QdrantVectorStore(
        client=qdrant_client,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
    )

    # Convert chunks → Documents
    docs = [Document(page_content=c["content"], metadata=c["metadata"]) for c in new_chunks]

    docs_to_add = []
    for d in docs:
        # Search for duplicates
        results = vectorstore.similarity_search(d.page_content, k=10)
        is_duplicate = any(
            r.page_content.strip() == d.page_content.strip()
            and r.metadata.get("source") == d.metadata.get("source")
            and r.metadata.get("page", -1) == d.metadata.get("page", -1)
            for r in results
        )
        if not is_duplicate:
            docs_to_add.append(d)

    if docs_to_add:
        vectorstore.add_documents(docs_to_add)
        print(f"{len(docs_to_add)} new chunks stored in Qdrant.")
    else:
        print("No new documents to add (all already exist).")


# Save chunk metadata

def save_chunks():
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)


# Main

if __name__ == "__main__":
    existing_files = [os.path.join(PDF_DIR, f) for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    processed_files = {c["metadata"].get("source") for c in all_chunks}

    for pdf in existing_files:
        if pdf not in processed_files:
            print(f"Processing: {pdf}")
            new_chunks = process_pdf(pdf)
            all_chunks.extend(new_chunks)
            save_chunks()
            update_qdrant(new_chunks)

    print("Embedding completed. Data is now in Qdrant.")
