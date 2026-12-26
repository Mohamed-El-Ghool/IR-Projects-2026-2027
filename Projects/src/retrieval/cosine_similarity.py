"""Sparse cosine similarity utilities for OpportunityHub.

The project's TF-IDF matrix is stored as (terms, documents). Each document
column is L2-normalized by TfidfTransformer, and query vectors are normalized
before scoring. This module makes that cosine calculation explicit.
"""
from __future__ import annotations
import numpy as np
from scipy.sparse import csr_matrix

def cosine_scores(query_vector: csr_matrix, document_matrix) -> np.ndarray:
    """Return cosine similarity for one query against every document column."""
    if query_vector.shape[0] != 1:
        raise ValueError("query_vector must contain exactly one row")
    if query_vector.shape[1] != document_matrix.shape[0]:
        raise ValueError(
            f"Dimension mismatch: query has {query_vector.shape[1]} terms, "
            f"document matrix has {document_matrix.shape[0]} terms"
        )
    q = query_vector.tocsr().astype(np.float64)
    docs = document_matrix.tocsr().astype(np.float64)
    q_norm = float(np.sqrt(q.multiply(q).sum()))
    if q_norm == 0 or q.nnz == 0:
        return np.zeros(docs.shape[1], dtype=np.float64)
    # Normalize defensively; TF-IDF document columns are normally already unit length.
    q = q / q_norm
    doc_norms = np.sqrt(np.asarray(docs.multiply(docs).sum(axis=0)).ravel())
    safe_norms = np.where(doc_norms > 0, doc_norms, 1.0)
    scores = np.asarray((q @ docs).toarray()).ravel() / safe_norms
    return np.clip(scores, 0.0, 1.0)

if __name__ == "__main__":
    from scipy.sparse import csr_matrix
    q = csr_matrix([[1.0, 0.0]])
    d = csr_matrix([[1.0, 0.0], [0.0, 1.0]])
    result = cosine_scores(q, d)
    assert np.allclose(result, [1.0, 0.0])
    print("Cosine Similarity self-test: PASSED")
