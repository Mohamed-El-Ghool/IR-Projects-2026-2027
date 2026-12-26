"""Multilingual semantic search using Sentence Transformers."""

from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class SemanticSearch:

    def __init__(self):
        print("Loading multilingual embedding model...")
        self.model = SentenceTransformer(MODEL_NAME)
        print("Model loaded successfully.")

    def encode_query(self, query):
        """
        Convert a search query into a normalized embedding.
        Supports Arabic and English.
        """
        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding[0]

    def encode_documents(self, documents, batch_size=32):
        """
        Convert a list of documents into embeddings.
        """
        return self.model.encode(
            documents,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )