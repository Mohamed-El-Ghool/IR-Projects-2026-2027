
from keyword_search import load_chunks, build_bm25_index, keyword_search

from hybrid_search import (
    load_semantic_components,
    semantic_search,
    reciprocal_rank_fusion
)

from answer_generation import generate_answer


# ==========================================
# CONFIGURATION
# ==========================================

TOP_K = 5
KEYWORD_CANDIDATES = 10


# ==========================================
# DISPLAY ANSWER
# ==========================================

def display_answer(question, result):

    print("\n" + "=" * 65)
    print("RAG LECTURE ASSISTANT")
    print("=" * 65)

    print("\nQuestion:")
    print(question)

    print("\nGenerated Answer:")
    print(result["answer"])

    print("\nSources:")

    if not result["sources"]:
        print("No sources found.")

    for source in result["sources"]:

        print(
            f"- {source['source']} | Page: {source['page']}"
        )

    print("\n" + "=" * 65)


# ==========================================
# DEBUG HYBRID RESULTS
# ==========================================

def debug_hybrid_results(hybrid_results):

    print("\n" + "=" * 60)
    print("DEBUGGING HYBRID RESULTS")
    print("=" * 60)

    for i, chunk in enumerate(hybrid_results, start=1):

        print(f"\nChunk {i}")
        print("ID:", chunk.get("id"))
        print("Source:", chunk.get("source"))
        print("Page:", chunk.get("page"))
        print("Text:", chunk.get("text"))

        print("-" * 60)


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 65)
    print("RAG LECTURE ASSISTANT")
    print("HYBRID RETRIEVAL + ANSWER GENERATION")
    print("=" * 65)

    # Load chunks
    chunks = load_chunks()

    # Build BM25
    bm25 = build_bm25_index(chunks)

    # Load Semantic Search
    model, collection = load_semantic_components()

    print("\nLoading complete!")
    print("RAG Assistant is ready!")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nEnter your question: ").strip()

        if question.lower() == "exit":
            print("\nRAG Assistant stopped.")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        # ======================================
        # SEMANTIC SEARCH
        # ======================================

        semantic_results = semantic_search(
            question,
            model,
            collection
        )

        # ======================================
        # KEYWORD SEARCH
        # ======================================

        keyword_results = keyword_search(
            question,
            bm25,
            chunks,
            KEYWORD_CANDIDATES
        )

        # ======================================
        # HYBRID RETRIEVAL + RANKING
        # ======================================

        hybrid_results = reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            chunks,
            TOP_K
        )

        # ======================================
        # DEBUG RETRIEVED CHUNKS
        # ======================================

        debug_hybrid_results(hybrid_results)

        # ======================================
        # ANSWER GENERATION
        # ======================================

        print("\nGenerating Answer...")

        result = generate_answer(
            question,
            hybrid_results
        )

        # ======================================
        # DISPLAY
        # ======================================

        display_answer(
            question,
            result
        )


if __name__ == "__main__":
    main()
