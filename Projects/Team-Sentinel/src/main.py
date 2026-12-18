#!/usr/bin/env python3
"""Sentinel: a small Cyber-Security Information Retrieval engine.
Core pipeline: Wikipedia crawl -> preprocessing -> inverted index/TF -> TF-IDF/BM25
-> ranking, Boolean retrieval, optional sentence-transformers, and evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
DOCS_FILE = DATA / "documents.json"
INDEX_FILE = DATA / "inverted_index.json"
MATRIX_FILE = DATA / "term_document_matrix.csv"

SEEDS = [
    ("Computer security", "computer_security"), ("Malware", "malware"),
    ("Phishing", "phishing"), ("Ransomware", "ransomware"),
    ("Firewall (computing)", "firewall"), ("Encryption", "encryption"),
    ("Denial-of-service attack", "dos_attack"), ("SQL injection", "sql_injection"),
    ("Intrusion detection system", "intrusion_detection"),
    ("Multi-factor authentication", "mfa"), ("Cross-site scripting", "xss"),
]
TOKEN_RE = re.compile(r"[a-z0-9]+")
FALLBACK_STOPWORDS = set("a an and are as at be been but by for from has have he her his i if in into is it its me my no not of on or our she that the their them there they this to was we were what when where which who with you your".split())


def load_stopwords():
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except Exception:
        return FALLBACK_STOPWORDS


def make_stemmer():
    try:
        from nltk.stem.snowball import SnowballStemmer
        return SnowballStemmer("english")
    except Exception:
        return None


class Preprocessor:
    """Lowercase tokenization, stop-word removal, and Snowball stemming."""
    def __init__(self, use_stop=True, use_stem=True):
        self.stopwords = load_stopwords() if use_stop else set()
        self.stemmer = make_stemmer() if use_stem else None

    def process(self, text):
        terms = []
        for token in TOKEN_RE.findall(text.lower()):
            if token in self.stopwords:
                continue
            terms.append(self.stemmer.stem(token) if self.stemmer else token)
        return terms


def crawl(num_docs=10, words_per_doc=700):
    import requests
    from bs4 import BeautifulSoup
    DATA.mkdir(exist_ok=True)
    documents = []
    for title, slug in SEEDS:
        if len(documents) >= num_docs:
            break
        url = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
        try:
            response = requests.get(url, headers={"User-Agent": "SentinelIR/1.0"}, timeout=20)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
            content = soup.select_one("#mw-content-text")
            paragraphs = [re.sub(r"\s+", " ", p.get_text(" ")).strip() for p in content.find_all("p")] if content else []
            text = " ".join(p for p in paragraphs if len(p.split()) >= 8)
            text = " ".join(text.split()[:words_per_doc])
            if len(text.split()) < 50:
                continue
            doc_id = len(documents)
            filename = f"{doc_id:02d}_{slug}.txt"
            (DATA / filename).write_text(text, encoding="utf-8")
            documents.append({"id": doc_id, "slug": slug, "title": title, "url": url, "file": filename, "text": text})
            print(f"saved {filename} ({len(text.split())} words)")
            time.sleep(0.4)
        except Exception as exc:
            print(f"skip {title}: {exc}")
    DOCS_FILE.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    return documents


def load_documents():
    if not DOCS_FILE.exists():
        raise FileNotFoundError("No collection. Run: python main.py crawl")
    return json.loads(DOCS_FILE.read_text(encoding="utf-8"))


def build_inverted_index(doc_tokens):
    index = {}
    for doc_id, tokens in enumerate(doc_tokens):
        for term, tf in Counter(tokens).items():
            index.setdefault(term, {})[str(doc_id)] = tf
    return index


def term_document_matrix(index, n_docs):
    return {term: [int(str(i) in posting) for i in range(n_docs)] for term, posting in index.items()}


class SearchEngine:
    """TF-IDF/cosine and BM25 keyword retrieval over one shared term space."""
    def __init__(self, documents, scorer="tfidf"):
        self.documents, self.scorer = documents, scorer
        self.pre = Preprocessor()
        self.tokens = [self.pre.process(d["text"]) for d in documents]
        self.lengths = [len(t) for t in self.tokens]
        self.avgdl = sum(self.lengths) / max(len(self.lengths), 1)
        self.index = build_inverted_index(self.tokens)
        self.df = {t: len(p) for t, p in self.index.items()}
        n = len(documents)
        self.idf = {t: math.log((n + 1) / (df + 1)) + 1 for t, df in self.df.items()}
        self.weights = {t: {int(d): (1 + math.log(tf)) * self.idf[t] for d, tf in p.items()} for t, p in self.index.items()}
        self.norms = [math.sqrt(sum(w.get(i, 0) ** 2 for w in self.weights.values())) for i in range(n)]

    def query_terms(self, query):
        return [t for t in self.pre.process(query) if t in self.index]

    def tfidf_scores(self, query):
        qtf = Counter(self.query_terms(query))
        q = {t: (1 + math.log(c)) * self.idf[t] for t, c in qtf.items()}
        qnorm = math.sqrt(sum(v * v for v in q.values()))
        scores = [0.0] * len(self.documents)
        for term, qw in q.items():
            for doc_id, dw in self.weights[term].items():
                scores[doc_id] += qw * dw
        for i in range(len(scores)):
            denom = qnorm * self.norms[i]
            scores[i] = scores[i] / denom if denom else 0.0
        return scores

    def bm25_scores(self, query, k1=1.5, b=0.75):
        scores = [0.0] * len(self.documents)
        n = len(self.documents)
        for term in set(self.query_terms(query)):
            df = self.df[term]
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for doc_id, tf in self.index[term].items():
                doc_id = int(doc_id)
                norm = tf + k1 * (1 - b + b * self.lengths[doc_id] / max(self.avgdl, 1))
                scores[doc_id] += idf * tf * (k1 + 1) / norm
        return scores

    def scores(self, query):
        return self.bm25_scores(query) if self.scorer == "bm25" else self.tfidf_scores(query)

    def rank(self, query, top_k=10):
        scores = self.scores(query)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [{"rank": r + 1, "doc_id": i, "score": round(scores[i], 5), "title": self.documents[i]["title"], "url": self.documents[i]["url"], "snippet": self.documents[i]["text"][:240] + "..."} for r, i in enumerate(order[:top_k]) if scores[i] > 0]


def boolean_search(query, engine):
    """Evaluate AND/OR/NOT with parentheses; adjacent terms imply AND."""
    tokens = re.findall(r"\(|\)|[A-Za-z0-9]+", query)
    universe, pos = set(range(len(engine.documents))), 0
    def peek(): return tokens[pos] if pos < len(tokens) else None
    def atom():
        nonlocal pos
        token = peek()
        if token is None: raise ValueError("incomplete Boolean query")
        if token == "(":
            pos += 1; result = expr()
            if peek() != ")": raise ValueError("missing )")
            pos += 1; return result
        if token in (")", "AND", "OR"): raise ValueError(f"unexpected {token}")
        pos += 1; terms = engine.pre.process(token)
        return set(map(int, engine.index.get(terms[0], {}).keys())) if terms else set()
    def neg():
        nonlocal pos
        if peek() == "NOT": pos += 1; return universe - neg()
        return atom()
    def conj():
        nonlocal pos
        result = neg()
        while peek() not in (None, ")", "OR"):
            if peek() == "AND": pos += 1
            result &= neg()
        return result
    def expr():
        nonlocal pos
        result = conj()
        while peek() == "OR": pos += 1; result |= conj()
        return result
    result = expr()
    if pos != len(tokens): raise ValueError(f"unexpected {tokens[pos]}")
    return sorted(result)


def semantic_scores(query, documents):
    """Optional semantic retrieval using sentence-transformers and normalized cosine."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install optional semantic dependency: pip install sentence-transformers") from exc
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode([d["text"] for d in documents], normalize_embeddings=True)
    q = model.encode([query], normalize_embeddings=True)[0]
    return [float(v @ q) for v in vectors]


TEST_QUERIES = [("malware infection", {"malware"}), ("fraudulent password emails", {"phishing"}), ("encrypt files ransom", {"ransomware"}), ("network traffic barrier", {"firewall"}), ("cryptographic keys", {"encryption"}), ("SQL database attack", {"sql_injection"}), ("second factor login", {"mfa"})]


def metrics(ranked, relevant, k=5):
    hits = [int(d in relevant) for d in ranked]
    precision = sum(hits[:k]) / max(k, 1)
    recall = sum(hits[:k]) / max(len(relevant), 1)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ap = sum(sum(hits[:i]) / i for i in range(1, len(hits) + 1) if hits[i - 1]) / max(len(relevant), 1)
    rr = next((1 / i for i, h in enumerate(hits, 1) if h), 0.0)
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits[:k]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return {"precision": precision, "recall": recall, "f1": f1, "AP": ap, "RR": rr, "NDCG": dcg / ideal if ideal else 0.0}


def evaluate(engine):
    by_slug = {d["slug"]: d["id"] for d in engine.documents}
    rows = []
    for query, slugs in TEST_QUERIES:
        relevant = {by_slug[s] for s in slugs if s in by_slug}
        if not relevant: continue
        ranked = [r["doc_id"] for r in engine.rank(query, len(engine.documents))]
        rows.append(metrics(ranked, relevant))
    keys = ["precision", "recall", "f1", "AP", "RR", "NDCG"]
    return {"queries": len(rows), "MAP": sum(r["AP"] for r in rows) / max(len(rows), 1), "MRR": sum(r["RR"] for r in rows) / max(len(rows), 1), **{k: sum(r[k] for r in rows) / max(len(rows), 1) for k in keys if k not in ("AP", "RR")}}


def serve(host="127.0.0.1", port=8000):
    """Run the small local web interface over the same search engine."""
    import uvicorn
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="Sentinel Information Retrieval")
    static_dir = BASE / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(static_dir / "index.html")

    @app.get("/api/stats")
    def stats():
        docs = load_documents()
        return {"documents": len(docs), "collection": "Sentinel Cyber-Security"}

    @app.post("/api/search")
    def api_search(payload: dict):
        query = str(payload.get("query", "")).strip()
        mode = str(payload.get("mode", "keyword")).lower()
        top_k = max(1, min(int(payload.get("top_k", 10)), 50))
        if not query:
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        if mode not in {"keyword", "semantic"}:
            raise HTTPException(status_code=400, detail="Mode must be keyword or semantic")
        docs = load_documents()
        if mode == "semantic":
            scores = semantic_scores(query, docs)
            order = sorted(range(len(docs)), key=lambda i: (-scores[i], i))[:top_k]
            results = [{"rank": r + 1, "doc_id": i, "score": round(scores[i], 5), "title": docs[i]["title"], "url": docs[i]["url"], "snippet": docs[i]["text"][:240] + "..."} for r, i in enumerate(order) if scores[i] > 0]
        else:
            results = SearchEngine(docs, "bm25").rank(query, top_k)
        return {"query": query, "mode": mode, "method": "BM25" if mode == "keyword" else "Sentence Transformers", "count": len(results), "results": results}

    print(f"Open http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


def build():
    docs = load_documents(); engine = SearchEngine(docs)
    DATA.mkdir(exist_ok=True)
    (DATA / "tokens").mkdir(exist_ok=True); (DATA / "stems").mkdir(exist_ok=True)
    for d, tokens in zip(docs, engine.tokens):
        (DATA / "tokens" / d["file"]).write_text(" ".join(TOKEN_RE.findall(d["text"].lower())), encoding="utf-8")
        (DATA / "stems" / d["file"]).write_text(" ".join(tokens), encoding="utf-8")
    INDEX_FILE.write_text(json.dumps(engine.index, indent=2), encoding="utf-8")
    with MATRIX_FILE.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh); writer.writerow(["term"] + [d["file"] for d in docs])
        for term, row in sorted(term_document_matrix(engine.index, len(docs)).items()): writer.writerow([term] + row)
    print(f"built {len(docs)} documents, {len(engine.index)} terms")


def main():
    parser = argparse.ArgumentParser(description="Sentinel Cyber-Security IR")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("crawl").add_argument("--num-docs", type=int, default=10)
    sub.add_parser("build")
    s = sub.add_parser("search"); s.add_argument("query"); s.add_argument("--top-k", type=int, default=10); s.add_argument("--scorer", choices=["tfidf", "bm25"], default="tfidf"); s.add_argument("--mode", choices=["keyword", "semantic"], default="keyword")
    b = sub.add_parser("boolean"); b.add_argument("query")
    sub.add_parser("evaluate")
    v = sub.add_parser("serve"); v.add_argument("--host", default="127.0.0.1"); v.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "crawl": crawl(args.num_docs)
    elif args.command == "build": build()
    elif args.command == "serve":
        serve(args.host, args.port)
    else:
        docs = load_documents(); engine = SearchEngine(docs, getattr(args, "scorer", "tfidf"))
        if args.command == "search":
            if args.mode == "semantic":
                scores = semantic_scores(args.query, docs); order = sorted(range(len(docs)), key=lambda i: -scores[i])[:args.top_k]
                print(json.dumps([{**docs[i], "score": round(scores[i], 5)} for i in order], ensure_ascii=False, indent=2))
            else: print(json.dumps(engine.rank(args.query, args.top_k), ensure_ascii=False, indent=2))
        elif args.command == "boolean": print(json.dumps(boolean_search(args.query, engine)))
        elif args.command == "evaluate": print(json.dumps(evaluate(engine), indent=2))


if __name__ == "__main__":
    main()
