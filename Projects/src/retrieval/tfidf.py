import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz, save_npz
from sklearn.feature_extraction.text import TfidfTransformer


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = ROOT_DIR / "data" / "index"
OUTPUT_DIR = ROOT_DIR / "data" / "retrieval"

MATRIX_PATH = INDEX_DIR / "term_document_matrix.npz"
VOCAB_PATH = INDEX_DIR / "vocabulary.json"
DOC_IDS_PATH = INDEX_DIR / "document_ids.json"

TFIDF_PATH = OUTPUT_DIR / "tfidf_matrix.npz"
IDF_PATH = OUTPUT_DIR / "idf_scores.json"


def main():

    print("=" * 60)
    print("OPPORTUNITYHUB - TF-IDF")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load Term-Document Matrix
    print("\nLoading Term-Document Matrix...")

    term_document_matrix = load_npz(MATRIX_PATH)

    with open(VOCAB_PATH, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    with open(DOC_IDS_PATH, "r", encoding="utf-8") as file:
        document_ids = json.load(file)

    print(f"Documents: {len(document_ids):,}")
    print(f"Vocabulary: {len(vocabulary):,}")
    print(f"Matrix shape: {term_document_matrix.shape}")

    # Calculate TF-IDF
    print("\nCalculating TF-IDF...")

    transformer = TfidfTransformer(
        norm="l2",
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=True
    )

    tfidf_matrix = transformer.fit_transform(
        term_document_matrix.T
    ).T.tocsr()

    # Save TF-IDF matrix
    save_npz(TFIDF_PATH, tfidf_matrix)

    # Save IDF scores
    idf_scores = {
        term: float(transformer.idf_[index])
        for term, index in vocabulary.items()
    }

    with open(IDF_PATH, "w", encoding="utf-8") as file:
        json.dump(idf_scores, file, ensure_ascii=False)

    # Statistics
    print("\nTF-IDF RESULTS")
    print("-" * 60)

    print(f"Documents: {len(document_ids):,}")
    print(f"Unique terms: {len(vocabulary):,}")
    print(f"Non-zero entries: {tfidf_matrix.nnz:,}")
    print(f"Matrix shape: {tfidf_matrix.shape}")
    print(f"Matrix density: {tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1]) * 100:.4f}%")

    print("\nTOP IDF TERMS")
    print("-" * 60)

    top_terms = sorted(
        idf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )[:15]

    for term, score in top_terms:
        print(f"{term}: {score:.4f}")

    print("\nOUTPUT FILES")
    print("-" * 60)

    print(TFIDF_PATH)
    print(IDF_PATH)

    print("\nTF-IDF completed successfully!")


if __name__ == "__main__":
    main()