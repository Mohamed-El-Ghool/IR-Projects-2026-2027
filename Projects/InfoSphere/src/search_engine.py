import os
import re
import json
import math
from collections import Counter

import numpy as np
from numpy.linalg import norm
import spacy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])


def preprocess(text):
    doc = nlp(text)
    return [token.lemma_.lower() for token in doc if token.is_alpha and not token.is_stop]


def cosine_similarity(v1, v2):
    denominator = norm(v1) * norm(v2)
    return 0.0 if denominator == 0 else np.dot(v1, v2) / denominator


def make_snippet(text, query, length=200):
    text = text.replace('Section Navigation', '')
    lowered = text.lower()
    words = [w for w in re.findall(r'[a-z]+', query.lower()) if not nlp.vocab[w].is_stop]
    positions = [lowered.find(w) for w in words if lowered.find(w) != -1]
    start = max(min(positions) - 60, 0) if positions else 0
    if start > 0 and not text[start - 1].isspace():
        next_space = text.find(' ', start)
        if next_space != -1:
            start = next_space + 1
    return text[start:start + length].replace('\n', ' ').strip()


# Load the crawled documents.
with open(os.path.join(BASE_DIR, 'documents.json'), 'r', encoding='utf-8') as f:
    documents = json.load(f)

# Preprocess documents once and cache the terms.
terms_path = os.path.join(BASE_DIR, 'docs_terms.json')
if os.path.exists(terms_path):
    with open(terms_path, 'r', encoding='utf-8') as f:
        docs_terms = json.load(f)
else:
    docs_terms = [preprocess(doc['text']) for doc in documents]
    with open(terms_path, 'w', encoding='utf-8') as f:
        json.dump(docs_terms, f)

# Build the inverted index: term -> {document_id: term_frequency}.
inverted_index = {}
for doc_id, terms in enumerate(docs_terms):
    for term, tf in Counter(terms).items():
        inverted_index.setdefault(term, {})[doc_id] = tf

# Build TF-IDF document vectors.
N = len(documents)
idf = {term: math.log(N / len(postings)) for term, postings in inverted_index.items()}
vocabulary = sorted(inverted_index)
term_position = {term: i for i, term in enumerate(vocabulary)}

doc_vectors = np.zeros((N, len(vocabulary)))
for term, postings in inverted_index.items():
    for doc_id, tf in postings.items():
        doc_vectors[doc_id][term_position[term]] = (1 + math.log(tf)) * idf[term]

title_vectors = np.zeros((N, len(vocabulary)))
for doc_id, doc in enumerate(documents):
    for term, tf in Counter(preprocess(doc['title'])).items():
        if term in term_position:
            title_vectors[doc_id][term_position[term]] = (1 + math.log(tf)) * idf[term]

TITLE_BOOST = 0.5


def search(query, top_x=10):
    """Keyword search using TF-IDF and cosine similarity."""
    query_terms = preprocess(query)
    query_vector = np.zeros(len(vocabulary))
    for term, tf in Counter(query_terms).items():
        if term in term_position:
            query_vector[term_position[term]] = (1 + math.log(tf)) * idf[term]

    scores = [
        float(
            cosine_similarity(query_vector, doc_vectors[i])
            + TITLE_BOOST * cosine_similarity(query_vector, title_vectors[i])
        ) / (1 + TITLE_BOOST)
        for i in range(N)
    ]
    ranked = sorted(range(N), key=lambda i: scores[i], reverse=True)

    results = []
    for rank, i in enumerate(ranked[:top_x], 1):
        if scores[i] == 0:
            break
        results.append({
            'rank': rank,
            'score': round(float(scores[i]), 4),
            'title': documents[i]['title'],
            'url': documents[i]['url'],
            'snippet': make_snippet(documents[i]['text'], query),
        })
    return results


# Semantic Search is initialized only when the user selects it.
_semantic_model = None
_semantic_collection = None


def chunk_text(text, max_words=150, overlap=30):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(' '.join(words[start:start + max_words]))
        if start + max_words >= len(words):
            break
        start += max_words - overlap
    return chunks


def initialize_semantic_search():
    """Load the embedding model and persistent ChromaDB collection.

    If this is the first run, create and save the document chunk embeddings.
    Later runs reuse the saved collection instead of rebuilding it.
    """
    global _semantic_model, _semantic_collection
    if _semantic_model is not None and _semantic_collection is not None:
        return

    import chromadb
    from sentence_transformers import SentenceTransformer

    _semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
    chroma_path = os.path.join(BASE_DIR, 'chroma_db')
    client = chromadb.PersistentClient(path=chroma_path)
    _semantic_collection = client.get_or_create_collection(
        name='articles',
        metadata={'hnsw:space': 'cosine'},
    )

    if _semantic_collection.count() == 0:
        chunk_ids, chunk_texts, chunk_metadatas = [], [], []
        for doc in documents:
            clean_text = doc['text'].replace('Section Navigation', '')
            for chunk_number, chunk in enumerate(chunk_text(clean_text)):
                chunk_ids.append(f"{doc['id']}-{chunk_number}")
                chunk_texts.append(chunk)
                chunk_metadatas.append({'doc_id': int(doc['id']), 'chunk': chunk_number})

        if chunk_texts:
            embeddings = _semantic_model.encode(
                chunk_texts,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            # Add in batches to stay within ChromaDB request limits.
            batch_size = 500
            for start in range(0, len(chunk_texts), batch_size):
                end = start + batch_size
                _semantic_collection.add(
                    ids=chunk_ids[start:end],
                    embeddings=embeddings[start:end].tolist(),
                    documents=chunk_texts[start:end],
                    metadatas=chunk_metadatas[start:end],
                )


def semantic_search(query, top_x=10, n_chunks=100):
    """Semantic search using Sentence Transformers and ChromaDB."""
    initialize_semantic_search()
    if _semantic_collection.count() == 0:
        return []

    query_embedding = _semantic_model.encode([query], normalize_embeddings=True)
    result_count = min(n_chunks, _semantic_collection.count())
    response = _semantic_collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=result_count,
        include=['documents', 'distances', 'metadatas'],
    )

    # Keep the highest-ranked chunk for each document.
    best_by_document = {}
    for i, metadata in enumerate(response['metadatas'][0]):
        doc_id = int(metadata['doc_id'])
        if doc_id not in best_by_document:
            best_by_document[doc_id] = (
                1 - float(response['distances'][0][i]),
                response['documents'][0][i],
            )

    results = []
    for rank, (doc_id, (similarity, chunk)) in enumerate(
        list(best_by_document.items())[:top_x], 1
    ):
        results.append({
            'rank': rank,
            'score': round(similarity, 4),
            'title': documents[doc_id]['title'],
            'url': documents[doc_id]['url'],
            'snippet': chunk[:200].replace('\n', ' ').strip(),
        })
    return results
