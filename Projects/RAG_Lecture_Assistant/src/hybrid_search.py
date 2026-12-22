
import json
import numpy as np
import chromadb

from pathlib import Path
from sentence_transformers import SentenceTransformer

from keyword_search import load_chunks, build_bm25_index, keyword_search


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CHROMA_PATH = BASE_DIR / "chroma_db"

MODEL_NAME = "BAAI/bge-m3"

COLLECTION_NAME = "lecture_chunks"

TOP_K = 5

SEMANTIC_CANDIDATES = 10
KEYWORD_CANDIDATES = 10

RRF_K = 60


# ==========================================
# 2. LOAD SEMANTIC SEARCH COMPONENTS
# ==========================================

def load_semantic_components():

    print("\n[1] Loading Semantic Search...")

    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("Semantic Search loaded!")
    print("ChromaDB documents:", collection.count())

    return model, collection


# ==========================================
# 3. SEMANTIC SEARCH
# ==========================================

def semantic_search(query, model, collection, top_k=SEMANTIC_CANDIDATES):

    print("\n[2] Running Semantic Search...")

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count())
    )

    semantic_results = []

    ids = results["ids"][0]

    for rank, chunk_id in enumerate(ids, start=1):

        semantic_results.append({
            "id": chunk_id,
            "rank": rank
        })

    print("Semantic results:", len(semantic_results))

    return semantic_results


# ==========================================
# 4. RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    chunks,
    top_k=TOP_K
):

    print("\n[3] Combining Search Results using RRF...")

    rrf_scores = {}

    # Semantic Search rankings
    for result in semantic_results:

        chunk_id = result["id"]

        rank = result["rank"]

        score = 1 / (RRF_K + rank)

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + score
        )

    # BM25 rankings
    for rank, result in enumerate(keyword_results, start=1):

        chunk_id = result["id"]

        score = 1 / (RRF_K + rank)

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + score
        )

    # Sort by combined score
    ranked_results = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # Map chunk IDs to original documents
    final_results = []

    for chunk_id, score in ranked_results[:top_k]:

        try:
            index = int(chunk_id.split("_")[-1])
        except ValueError:
            print("Warning: Unknown chunk ID:", chunk_id)
            continue

        if index >= len(chunks):
            continue

        chunk = chunks[index]

        final_results.append({
            "id": chunk_id,
            "source": chunk["source"],
            "page": chunk["page"],
            "text": chunk["text"],
            "rrf_score": score
        })

    print("Hybrid results:", len(final_results))

    return final_results


# ==========================================
# 5. DISPLAY RESULTS
# ==========================================

def display_results(query, results):

    print("\n" + "=" * 65)
    print("HYBRID RETRIEVAL RESULTS")
    print("=" * 65)

    print("\nQuestion:", query)

    if not results:
        print("\nNo matching results found.")
        return

    for rank, result in enumerate(results, start=1):

        print("\n" + "-" * 65)

        print("Result:", rank)
        print("ID:", result["id"])
        print("Source:", result["source"])
        print("Page:", result["page"])

        print(
            "RRF Score:",
            f"{result['rrf_score']:.6f}"
        )

        print("\nText:")
        print(result["text"])

    print("\n" + "=" * 65)


# ==========================================
# 6. MAIN
# ==========================================

def main():

    print("=" * 65)
    print("RAG LECTURE ASSISTANT")
    print("HYBRID RETRIEVAL SYSTEM")
    print("=" * 65)

    # Load BM25
    chunks = load_chunks()

    bm25 = build_bm25_index(chunks)

    # Load Semantic Search
    model, collection = load_semantic_components()

    print("\nHybrid Retrieval is ready!")
    print("Type 'exit' to stop.")

    while True:

        query = input("\nEnter your question: ")

        if query.strip().lower() == "exit":
            print("\nHybrid Retrieval stopped.")
            break

        # Semantic Search
        semantic_results = semantic_search(
            query,
            model,
            collection
        )

        # Keyword Search
        keyword_results = keyword_search(
            query,
            bm25,
            chunks,
            KEYWORD_CANDIDATES
        )

        # Hybrid Ranking
        hybrid_results = reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            chunks,
            TOP_K
        )
        display_results(query, hybrid_results)

        # Display
        display_results(
            query,
            hybrid_results
        )


if __name__ == "__main__":
    main()
