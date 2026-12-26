import json
from pathlib import Path
from collections import Counter, defaultdict

from scipy.sparse import csr_matrix, save_npz
import numpy as np


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "opportunities_lemmatized.json"

OUTPUT_DIR = BASE_DIR / "data" / "index"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INVERTED_INDEX_FILE = OUTPUT_DIR / "inverted_index.json"
VOCABULARY_FILE = OUTPUT_DIR / "vocabulary.json"
DOCUMENT_IDS_FILE = OUTPUT_DIR / "document_ids.json"
TDM_FILE = OUTPUT_DIR / "term_document_matrix.npz"


# ==========================================
# DOCUMENT FIELDS
# ==========================================

TOKEN_FIELDS = [
    "title_lemmas",
    "description_lemmas",
    "organization_lemmas",
    "requirements_lemmas",
    "tags_lemmas"
]


# ==========================================
# BUILD INDEX
# ==========================================

def main():

    print("=" * 60)
    print("OPPORTUNITYHUB - DOCUMENT INDEXING")
    print("=" * 60)

    if not INPUT_FILE.exists():
        print("Error: Input dataset not found!")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    print(f"\nTotal documents: {len(data)}")

    vocabulary = {}
    inverted_index = defaultdict(list)

    matrix_rows = []
    matrix_cols = []
    matrix_values = []

    document_ids = []

    # ======================================
    # PROCESS DOCUMENTS
    # ======================================

    for doc_number, record in enumerate(data):

        document_id = str(record.get("id", doc_number))
        document_ids.append(document_id)

        # Combine available fields
        document_tokens = []

        for field in TOKEN_FIELDS:

            tokens = record.get(field, [])

            if isinstance(tokens, list):
                document_tokens.extend(
                    token.lower()
                    for token in tokens
                    if isinstance(token, str) and token.strip()
                )

        # Count terms in this document
        term_counts = Counter(document_tokens)

        for term, frequency in term_counts.items():

            # Assign vocabulary index
            if term not in vocabulary:
                vocabulary[term] = len(vocabulary)

            term_index = vocabulary[term]

            # TDM coordinates
            matrix_rows.append(term_index)
            matrix_cols.append(doc_number)
            matrix_values.append(frequency)

            # Inverted Index postings
            inverted_index[term].append({
                "doc_id": document_id,
                "tf": frequency
            })

    # ======================================
    # CREATE SPARSE TDM
    # ======================================

    matrix = csr_matrix(
        (
            np.array(matrix_values, dtype=np.int32),
            (
                np.array(matrix_rows),
                np.array(matrix_cols)
            )
        ),
        shape=(len(vocabulary), len(data)),
        dtype=np.int32
    )

    # ======================================
    # SAVE FILES
    # ======================================

    with open(INVERTED_INDEX_FILE, "w", encoding="utf-8") as file:
        json.dump(
            dict(inverted_index),
            file,
            ensure_ascii=False
        )

    with open(VOCABULARY_FILE, "w", encoding="utf-8") as file:
        json.dump(
            vocabulary,
            file,
            ensure_ascii=False,
            indent=2
        )

    with open(DOCUMENT_IDS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            document_ids,
            file,
            ensure_ascii=False,
            indent=2
        )

    save_npz(TDM_FILE, matrix)

    # ======================================
    # RESULTS
    # ======================================

    print("\nINDEXING RESULTS")
    print("-" * 60)

    print(f"Documents: {matrix.shape[1]}")
    print(f"Unique terms: {matrix.shape[0]}")
    print(f"Non-zero entries: {matrix.nnz}")

    print(
        f"Matrix shape: "
        f"{matrix.shape[0]} x {matrix.shape[1]}"
    )

    print(
        f"Matrix density: "
        f"{(matrix.nnz / (matrix.shape[0] * matrix.shape[1])) * 100:.4f}%"
    )

    print("\nMost frequent indexed terms:")

    term_frequencies = Counter()

    for term, postings in inverted_index.items():
        term_frequencies[term] = sum(
            posting["tf"] for posting in postings
        )

    for term, frequency in term_frequencies.most_common(15):
        print(f"{term}: {frequency}")

    print("\nSAMPLE INVERTED INDEX")

    sample_terms = list(inverted_index.keys())[:3]

    for term in sample_terms:
        print(f"\n{term}:")
        print(inverted_index[term][:3])

    print("\nOUTPUT FILES")
    print("-" * 60)

    print(INVERTED_INDEX_FILE)
    print(VOCABULARY_FILE)
    print(DOCUMENT_IDS_FILE)
    print(TDM_FILE)

    print("\nDocument Indexing completed successfully!")


if __name__ == "__main__":
    main()