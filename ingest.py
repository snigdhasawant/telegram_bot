# ingest.py (updated)
import os
import sys
import time
from typing import List, Any

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()

# ---------------- CONFIG ----------------
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "rag_collection"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim
CHUNK_SIZE = 1000
BATCH_SIZE = 8

# ----------------- HELPERS -----------------
def load_pdf_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> List[str]:
    if not text:
        return []
    # simple character-based chunking (keeps order)
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

# ----------------- MAIN -----------------
def ingest(folder_path: str, batch_size: int = BATCH_SIZE):
    # sentence-transformers model (loads cached model or downloads once)
    print(f"Loading SentenceTransformer model '{MODEL_NAME}' (this may take a moment)...")
    smodel = SentenceTransformer(MODEL_NAME)
    print("Model loaded. Using device:", smodel.device)

    # Chroma client (persistent)
    client = chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings())
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        collection = client.get_collection(COLLECTION_NAME)
    else:
        # create collection without an embedding function (we pass embeddings directly)
        collection = client.create_collection(COLLECTION_NAME)

    print("📄 Loading PDFs from:", folder_path)

    total_files = 0
    for filename in sorted(os.listdir(folder_path)):
        if not filename.lower().endswith(".pdf"):
            continue
        total_files += 1
        pdf_path = os.path.join(folder_path, filename)
        print(f"\n➡ Processing {filename}")

        text = load_pdf_text(pdf_path)
        if not text.strip():
            print(f"   - warning: no text extracted from {filename}")
            continue

        chunks = chunk_text(text, chunk_size=CHUNK_SIZE)
        if not chunks:
            print(f"   - no chunks for {filename}")
            continue

        # generate embeddings in batches
        embeddings = []
        ids = []
        metadatas = []
        docs = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            # encode returns numpy array; convert to python lists
            batch_emb = smodel.encode(batch, show_progress_bar=False, convert_to_numpy=True)
            for j, emb in enumerate(batch_emb):
                embeddings.append(emb.tolist())
                idx = i + j
                ids.append(f"{filename}_{idx}")
                docs.append(batch[j])
                metadatas.append({"source": filename, "chunk": idx})

        # add to collection
        print(f"   - adding {len(chunks)} chunks to Chroma...")
        collection.add(
            ids=ids,
            documents=docs,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"✔ Ingested {filename} (chunks: {len(chunks)})")

    print("\n🎉 All done! Files processed:", total_files)
    print("Collection count (approx):", collection.count())

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <folder_with_pdfs>")
        sys.exit(1)

    folder = sys.argv[1]
    if not os.path.isdir(folder):
        print("Folder not found:", folder)
        sys.exit(1)

    ingest(folder)
