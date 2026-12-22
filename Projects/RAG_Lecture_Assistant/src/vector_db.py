
import json
import numpy as np
import chromadb

from pathlib import Path


# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "embeddings_output"

EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npy"

METADATA_PATH = OUTPUT_DIR / "chunks_metadata.json"

DB_PATH = BASE_DIR / "chroma_db"


# ==========================================
# 2. COLLECTION CONFIGURATION
# ==========================================

COLLECTION_NAME = "lecture_chunks"


# ==========================================
# 3. LOAD EMBEDDINGS AND METADATA
# ==========================================

def load_data():

    print("\n[1] Loading embeddings and metadata...")

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError("embeddings.npy not found!")

    if not METADATA_PATH.exists():
        raise FileNotFoundError("chunks_metadata.json not found!")

    embeddings = np.load(EMBEDDINGS_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if len(embeddings) != len(metadata):
        raise ValueError("Embeddings and metadata count mismatch!")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values!")

    print(f"Loaded vectors: {len(embeddings)}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")

    return embeddings, metadata


# ==========================================
# 4. CREATE CHROMA CLIENT
# ==========================================

def create_client():

    print("\n[2] Creating ChromaDB client...")

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    print("ChromaDB client created!")

    return client


# ==========================================
# 5. CREATE COLLECTION
# ==========================================

def create_collection(client):

    print("\n[3] Creating collection...")

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine"
        }
    )

    print(f"Collection: {COLLECTION_NAME}")

    return collection


# ==========================================
# 6. PREPARE DATA
# ==========================================

def prepare_data(embeddings, metadata):

    print("\n[4] Preparing data...")

    ids = [
        f"chunk_{i:04d}"
        for i in range(len(metadata))
    ]

    documents = [
        item["text"]
        for item in metadata
    ]

    metadatas = [
        {
            "source": item["source"],
            "page": int(item["page"])
        }
        for item in metadata
    ]

    vectors = embeddings.astype(np.float32).tolist()

    print(f"Prepared records: {len(ids)}")

    return ids, documents, metadatas, vectors


# ==========================================
# 7. STORE DATA IN CHROMADB
# ==========================================

def store_data(collection, ids, documents, metadatas, vectors):

    print("\n[5] Storing data in ChromaDB...")

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=vectors
    )

    print("Data stored successfully!")


# ==========================================
# 8. VERIFY DATABASE
# ==========================================

def verify_database(collection, total_chunks):

    print("\n[6] Verifying database...")

    total_records = collection.count()

    print(f"Database records: {total_records}")

    if total_records != total_chunks:
        raise ValueError("Database count mismatch!")

    sample = collection.get(
        ids=["chunk_0000"],
        include=["documents", "metadatas"]
    )

    if not sample["ids"]:
        raise ValueError("Sample record not found!")

    print("\nSample record:")

    print("ID:", sample["ids"][0])

    print("Source:", sample["metadatas"][0]["source"])

    print("Page:", sample["metadatas"][0]["page"])

    print("Database verification passed!")


# ==========================================
# 9. TEST SEMANTIC SEARCH
# ==========================================

def test_search(collection, embeddings):

    print("\n[7] Testing similarity search...")

    results = collection.query(
        query_embeddings=[
            embeddings[0].astype(np.float32).tolist()
        ],
        n_results=3,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    print("\nTop 3 similar chunks:")

    for i in range(len(results["ids"][0])):

        print(f"\nResult {i + 1}")

        print("ID:", results["ids"][0][i])

        print("Source:", results["metadatas"][0][i]["source"])

        print("Page:", results["metadatas"][0][i]["page"])

        print("Distance:", results["distances"][0][i])

        print("Text:", results["documents"][0][i][:150])


# ==========================================
# 10. MAIN
# ==========================================

def main():

    print("=" * 50)
    print("RAG LECTURE ASSISTANT")
    print("VECTOR DATABASE PIPELINE")
    print("=" * 50)

    embeddings, metadata = load_data()

    client = create_client()

    collection = create_collection(client)

    ids, documents, metadatas, vectors = prepare_data(
        embeddings,
        metadata
    )

    store_data(
        collection,
        ids,
        documents,
        metadatas,
        vectors
    )

    verify_database(
        collection,
        len(metadata)
    )

    test_search(
        collection,
        embeddings
    )

    print("\n" + "=" * 50)
    print("VECTOR DATABASE COMPLETED SUCCESSFULLY!")
    print("=" * 50)


if __name__ == "__main__":
    main()
