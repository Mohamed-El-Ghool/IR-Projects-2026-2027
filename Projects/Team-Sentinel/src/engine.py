import csv
import hashlib
import json
import math
import os
from collections import Counter

import numpy as np

from .config import (
    BEST_CONFIG_JSON,
    CHUNK_STRIDE,
    CHUNK_WORDS,
    DATA_DIR,
    EMB_CACHE,
    EMBEDDING_MODEL,
    HYBRID_KEYWORD_WEIGHT,
    HYBRID_SEMANTIC_WEIGHT,
    IDF_FLOOR,
    INDEX_JSON,
    MATRIX_CSV,
    VECTORS_JSON,
)
from .crawler import load_documents
from .indexing import build_inverted_index, build_term_document_matrix
from .preprocessing import Preprocessor, save_preprocessing_files


class SearchEngine:
    def __init__(self, docs, use_stem=True, use_stop=True, scorer="tfidf"):
        self.docs = docs
        self.N = len(docs)
        self.use_stem = use_stem
        self.use_stop = use_stop
        self.scorer = scorer
        self.pre = Preprocessor(use_stop=use_stop, use_stem=use_stem)

        self.doc_tokens = [self.pre.process(d["text"]) for d in docs]
        self.doc_len = np.array([len(t) for t in self.doc_tokens], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.N else 1.0
        self.inverted = build_inverted_index(self.doc_tokens)
        self.df = {t: len(p) for t, p in self.inverted.items()}

        self.idf = {t: max(math.log(self.N / df), IDF_FLOOR) for t, df in self.df.items()}
        self.weights = {
            t: {d: (1 + math.log(tf)) * self.idf[t] for d, tf in p.items()}
            for t, p in self.inverted.items()
        }
        norms = np.zeros(self.N)
        for postings in self.weights.values():
            for d, w in postings.items():
                norms[d] += w * w
        self.doc_norm = np.sqrt(norms)

    @property
    def vocabulary_size(self):
        return len(self.inverted)

    @property
    def total_tokens(self):
        return int(self.doc_len.sum())

    def doc_vector(self, doc_id):
        return {t: p[doc_id] for t, p in self.weights.items() if doc_id in p}

    def query_vector(self, query):
        terms = [t for t in self.pre.process(query) if t in self.inverted]
        tf = Counter(terms)
        return {t: (1 + math.log(c)) * self.idf[t] for t, c in tf.items()}

    def cosine_scores(self, query):
        qv = self.query_vector(query)
        scores = np.zeros(self.N)
        if not qv:
            return scores
        q_norm = math.sqrt(sum(w * w for w in qv.values()))
        for t, qw in qv.items():
            for d, dw in self.weights[t].items():
                scores[d] += qw * dw
        denom = q_norm * self.doc_norm
        np.divide(scores, denom, out=scores, where=denom > 0)
        scores[denom == 0] = 0.0
        return scores

    def bm25_scores(self, query, k1=1.5, b=0.75):
        scores = np.zeros(self.N)
        for t in set(self.pre.process(query)):
            if t not in self.inverted:
                continue
            df = self.df[t]
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
            for d, tf in self.inverted[t].items():
                norm = tf + k1 * (1 - b + b * self.doc_len[d] / self.avgdl)
                scores[d] += idf * tf * (k1 + 1) / norm
        return scores

    def keyword_scores(self, query):
        return self.bm25_scores(query) if self.scorer == "bm25" else self.cosine_scores(query)

    @staticmethod
    def rank(scores, top_k=None, only_positive=True):
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        if only_positive:
            order = [i for i in order if scores[i] > 0]
        order = order[:top_k] if top_k else order
        return [(i, float(scores[i])) for i in order]

    def snippet(self, doc_id, query, size=35):
        words = self.docs[doc_id]["text"].split()
        qterms = set(self.pre.process(query))
        if not words:
            return ""
        hits = [1 if any(t in qterms for t in self.pre.process(w)) else 0 for w in words]
        best_start, best = 0, -1
        window = sum(hits[:size])
        for start in range(0, max(1, len(words) - size + 1)):
            if start > 0:
                window += hits[start + size - 1] if start + size - 1 < len(words) else 0
                window -= hits[start - 1]
            if window > best:
                best, best_start = window, start
        text = " ".join(words[best_start:best_start + size])
        return ("... " if best_start > 0 else "") + text + " ..."

    def result_dict(self, rank, doc_id, score, preview):
        d = self.docs[doc_id]
        return {
            "rank": rank,
            "doc_id": doc_id,
            "score": round(float(score), 4),
            "title": d["title"],
            "url": d["url"],
            "file": d["file"],
            "document": f"{d['file']}  |  {d['url']}",
            "preview": preview,
        }

    def search_keyword(self, query, top_k=10):
        ranked = self.rank(self.keyword_scores(query), top_k)
        return [self.result_dict(i + 1, d, s, self.snippet(d, query)) for i, (d, s) in enumerate(ranked)]


class SemanticSearch:
    def __init__(self, docs):
        self.docs = docs
        self.model = None
        self.chunk_texts, self.chunk_doc = [], []
        for d in docs:
            words = d["text"].split()
            for start in range(0, max(1, len(words)), CHUNK_STRIDE):
                piece = words[start:start + CHUNK_WORDS]
                if len(piece) < 20 and start > 0:
                    break
                self.chunk_texts.append(" ".join(piece))
                self.chunk_doc.append(d["id"])
                if start + CHUNK_WORDS >= len(words):
                    break
        self.chunk_doc = np.array(self.chunk_doc)
        self.emb = None

    def _signature(self):
        h = hashlib.sha1((EMBEDDING_MODEL + f"{CHUNK_WORDS}-{CHUNK_STRIDE}").encode())
        for t in self.chunk_texts:
            h.update(t.encode("utf-8"))
        return h.hexdigest()

    def load(self):
        if self.emb is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError("sentence-transformers is not installed. Run: pip install sentence-transformers") from e
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        sig = self._signature()
        if os.path.exists(EMB_CACHE):
            cache = np.load(EMB_CACHE, allow_pickle=False)
            if str(cache["sig"]) == sig:
                self.emb = cache["emb"]
                return
        self.emb = self.model.encode(self.chunk_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        os.makedirs(DATA_DIR, exist_ok=True)
        np.savez(EMB_CACHE, emb=self.emb, sig=np.array(sig))

    def scores(self, query):
        self.load()
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = self.emb @ q
        doc_scores = np.full(len(self.docs), -1.0)
        best_chunk = {}
        for ci, d in enumerate(self.chunk_doc):
            if sims[ci] > doc_scores[d]:
                doc_scores[d] = sims[ci]
                best_chunk[int(d)] = self.chunk_texts[ci]
        return doc_scores, best_chunk


def _minmax(a):
    a = np.asarray(a, dtype=float)
    lo, hi = a.min(), a.max()
    return np.zeros_like(a) if hi - lo < 1e-12 else (a - lo) / (hi - lo)


def _short(text, n=45):
    w = text.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def search_semantic(engine, sem, query, top_k=10):
    scores, best = sem.scores(query)
    ranked = SearchEngine.rank(scores, top_k, only_positive=False)
    return [engine.result_dict(i + 1, d, s, _short(best.get(d, ""))) for i, (d, s) in enumerate(ranked)]


def search_hybrid(engine, sem, query, top_k=10):
    sem_scores, best = sem.scores(query)
    kw_scores = engine.keyword_scores(query)
    final = HYBRID_SEMANTIC_WEIGHT * _minmax(sem_scores) + HYBRID_KEYWORD_WEIGHT * _minmax(kw_scores)
    ranked = SearchEngine.rank(final, top_k, only_positive=False)
    return [engine.result_dict(i + 1, d, s, _short(best.get(d, ""))) for i, (d, s) in enumerate(ranked)]


def run_search(engine, sem, query, mode="hybrid", top_k=10):
    if mode == "keyword":
        return engine.search_keyword(query, top_k)
    if mode == "semantic":
        return search_semantic(engine, sem, query, top_k)
    if mode == "hybrid":
        return search_hybrid(engine, sem, query, top_k)
    raise ValueError("mode must be keyword, semantic or hybrid")


def method_label(engine, mode):
    kw = "BM25" if engine.scorer == "bm25" else "TF-IDF + cosine"
    return {
        "keyword": f"Keyword search ({kw})",
        "semantic": f"Semantic search ({EMBEDDING_MODEL.split('/')[-1]} embeddings + cosine)",
        "hybrid": f"Hybrid: {int(HYBRID_SEMANTIC_WEIGHT * 100)}% semantic + {int(HYBRID_KEYWORD_WEIGHT * 100)}% {kw}",
    }[mode]


def load_best_config():
    if os.path.exists(BEST_CONFIG_JSON):
        with open(BEST_CONFIG_JSON, encoding="utf-8") as fh:
            c = json.load(fh)
        return dict(use_stem=c["use_stem"], use_stop=c["use_stop"], scorer=c["scorer"])
    return dict(use_stem=True, use_stop=True, scorer="tfidf")


def build_engine(docs=None, **config):
    docs = docs or load_documents()
    return SearchEngine(docs, **(config or load_best_config()))


def build_index_files():
    docs = load_documents()
    save_preprocessing_files(docs)
    eng = SearchEngine(docs, **load_best_config())

    with open(INDEX_JSON, "w", encoding="utf-8") as fh:
        json.dump(eng.inverted, fh)
    matrix = build_term_document_matrix(eng.inverted, eng.N)
    with open(MATRIX_CSV, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["term"] + [d["file"] for d in docs])
        for t in sorted(matrix):
            wr.writerow([t] + matrix[t])
    with open(VECTORS_JSON, "w", encoding="utf-8") as fh:
        json.dump({docs[i]["file"]: {t: round(w, 4) for t, w in eng.doc_vector(i).items()} for i in range(eng.N)}, fh)

    print(f"documents: {eng.N} | tokens: {eng.total_tokens} | vocabulary: {eng.vocabulary_size}")
    return eng