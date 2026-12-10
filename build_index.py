"""Step 2: clean and chunk the book text, embed the chunks and store them in ChromaDB."""
import collections

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from rag import COLLECTION, DB_PATH, EMBEDDING_MODEL, chunk, embed

if __name__ == "__main__":
    load_dotenv(".env")
    with open("full_book_raw.txt", encoding="utf-8") as f:
        chunks = chunk(f.read())
    client = chromadb.PersistentClient(path=DB_PATH)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(COLLECTION)
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"]} for c in chunks],
        embeddings=embed(OpenAI(), [c["text"] for c in chunks]),
    )
    print(f"Stored {collection.count()} chunks in {DB_PATH} ({EMBEDDING_MODEL})")
    for source, n in sorted(collections.Counter(c["source"] for c in chunks).items()):
        print(f"  {n:4d}  {source}")
