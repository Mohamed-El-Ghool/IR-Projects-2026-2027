
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path


# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "chroma_db"


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "BAAI/bge-m3"

COLLECTION_NAME = "lecture_chunks"

TOP_K = 5


# ==========================================
# 3. LOAD EMBEDDING MODEL
# ==========================================

def load_model():

    print("\n[1] Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Model loaded successfully!")

    return model


# ==========================================
# 4. CONNECT TO CHROMADB
# ==========================================

def connect_database():

    print("\n[2] Connecting to ChromaDB...")

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}"
        )

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("Connected successfully!")

    print(f"Total chunks: {collection.count()}")

    return collection


# ==========================================
# 5. GENERATE QUERY EMBEDDING
# ==========================================

def generate_query_embedding(model, question):

    print("\n[3] Generating query embedding...")

    query_embedding = model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    print("Query embedding generated!")

    print(f"Vector dimensions: {query_embedding.shape[0]}")

    return query_embedding


# ==========================================
# 6. RETRIEVE RELEVANT CHUNKS
# ==========================================

def retrieve_chunks(collection, query_embedding, top_k=TOP_K):

    print("\n[4] Searching vector database...")

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    for i in range(len(results["ids"][0])):

        chunk = {
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "page": results["metadatas"][0][i]["page"],
            "distance": results["distances"][0][i]
        }

        retrieved_chunks.append(chunk)

    print(f"Retrieved chunks: {len(retrieved_chunks)}")

    return retrieved_chunks


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

def display_results(question, chunks):

    print("\n" + "=" * 60)

    print("RETRIEVAL RESULTS")

    print("=" * 60)

    print(f"\nQuestion: {question}")

    for i, chunk in enumerate(chunks, start=1):

        print("\n" + "-" * 60)

        print(f"Result {i}")

        print(f"ID: {chunk['id']}")

        print(f"Source: {chunk['source']}")

        print(f"Page: {chunk['page']}")

        print(f"Distance: {chunk['distance']:.4f}")

        print("\nText:")

        print(chunk["text"])

    print("\n" + "=" * 60)


# ==========================================
# 8. SEARCH FUNCTION
# ==========================================

def search(model, collection, question, top_k=TOP_K):

    if not question.strip():

        print("Please enter a valid question!")

        return []

    query_embedding = generate_query_embedding(
        model,
        question
    )

    chunks = retrieve_chunks(
        collection,
        query_embedding,
        top_k
    )

    display_results(question, chunks)

    return chunks


# ==========================================
# 9. MAIN
# ==========================================

def main():

    print("=" * 60)

    print("RAG LECTURE ASSISTANT")

    print("RETRIEVAL PIPELINE")

    print("=" * 60)

    model = load_model()

    collection = connect_database()

    print("\nRetrieval system is ready!")

    print("\nType 'exit' to stop.")

    while True:

        question = input(
            "\nEnter your question: "
        )

        if question.strip().lower() == "exit":

            print("\nRetrieval system stopped.")

            break

        search(
            model,
            collection,
            question,
            TOP_K
        )


if __name__ == "__main__":

    main()
