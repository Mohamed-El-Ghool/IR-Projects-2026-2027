
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_CHUNKS_PATH = BASE_DIR / "processed" / "chunks.json"
CHUNKS_PATH = BASE_DIR / "chunks.json"

TOP_K = 5


# ==========================================
# 2. LOAD CHUNKS
# ==========================================

def load_chunks():

    print("\n[1] Loading chunks...")

    if PROCESSED_CHUNKS_PATH.exists():
        chunks_path = PROCESSED_CHUNKS_PATH
    elif CHUNKS_PATH.exists():
        chunks_path = CHUNKS_PATH
    else:
        raise FileNotFoundError(
            "chunks.json not found in src or src/processed!"
        )

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError("Expected chunks.json to contain a list!")

    if not chunks:
        raise ValueError("chunks.json is empty!")

    for i, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Invalid chunk at index {i}")

        for key in ("source", "page", "text"):
            if key not in chunk:
                raise ValueError(
                    f"Missing key '{key}' in chunk {i}"
                )

    print(f"Loaded chunks: {len(chunks)}")
    print(f"Source file: {chunks_path}")

    return chunks


# ==========================================
# 3. TEXT TOKENIZATION
# ==========================================

def tokenize(text):

    tokens = re.findall(
        r"\w+",
        text.lower(),
        flags=re.UNICODE
    )

    return tokens


# ==========================================
# 4. BUILD BM25 INDEX
# ==========================================

def build_bm25_index(chunks):

    print("\n[2] Building BM25 index...")

    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    empty_documents = sum(
        1 for tokens in tokenized_corpus if not tokens
    )

    if empty_documents == len(chunks):
        raise ValueError("All chunks are empty!")

    bm25 = BM25Okapi(tokenized_corpus)

    print("BM25 index created successfully!")
    print(f"Total documents: {len(tokenized_corpus)}")
    print(f"Empty documents: {empty_documents}")

    return bm25


# ==========================================
# 5. KEYWORD SEARCH
# ==========================================

def keyword_search(query, bm25, chunks, top_k=TOP_K):

    print("\n[3] Searching using BM25...")

    query_tokens = tokenize(query)

    if not query_tokens:
        print("No valid keywords found!")
        return []

    scores = bm25.get_scores(query_tokens)

    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in ranked_indices:

        score = float(scores[index])

        if score <= 0:
            continue

        result = {
            "id": f"chunk_{index:04d}",
            "source": chunks[index]["source"],
            "page": chunks[index]["page"],
            "text": chunks[index]["text"],
            "score": score
        }

        results.append(result)

    return results


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

def display_results(query, results):

    print("\n" + "=" * 60)
    print("KEYWORD SEARCH RESULTS (BM25)")
    print("=" * 60)

    print(f"\nQuestion: {query}")

    if not results:
        print("\nNo matching chunks found.")
        return

    for i, result in enumerate(results, start=1):

        print("\n" + "-" * 60)

        print(f"Result {i}")
        print(f"ID: {result['id']}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page']}")
        print(f"BM25 Score: {result['score']:.4f}")

        print("\nText:")
        print(result["text"])

    print("\n" + "=" * 60)


# ==========================================
# 7. MAIN
# ==========================================

def main():

    print("=" * 60)
    print("RAG LECTURE ASSISTANT")
    print("KEYWORD SEARCH - BM25")
    print("=" * 60)

    chunks = load_chunks()

    bm25 = build_bm25_index(chunks)

    print("\nKeyword Search is ready!")
    print("Type 'exit' to stop.")

    while True:

        query = input("\nEnter your question: ")

        if query.strip().lower() == "exit":
            print("\nKeyword Search stopped.")
            break

        results = keyword_search(
            query,
            bm25,
            chunks,
            TOP_K
        )

        display_results(query, results)


if __name__ == "__main__":
    main()
