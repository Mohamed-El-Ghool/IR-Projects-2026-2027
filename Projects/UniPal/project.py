import hashlib
import html
import io
import csv
import json
import math
import os
import re
import time
from collections import defaultdict, deque
from importlib.util import find_spec
from urllib import robotparser
from urllib.parse import unquote, urldefrag, urljoin, urlparse

import nltk
import numpy as np
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from nltk.corpus import stopwords, wordnet
from nltk.stem import (
    LancasterStemmer,
    PorterStemmer,
    SnowballStemmer,
    WordNetLemmatizer,
)
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import pypdf

    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

# Optional heavy libraries: detected here, imported only when they are used.
HAS_SPACY = find_spec("spacy") is not None
HAS_CHROMA = find_spec("chromadb") is not None
HAS_SENTENCE_TRANSFORMERS = find_spec("sentence_transformers") is not None

APP_NAME = "UniPal"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CRAWL_CACHE_FILE = os.path.join(BASE_DIR, "crawled_pages.json")
CHROMA_DIR = os.path.join(BASE_DIR, "unipal_chroma")

# Seeds about Information Retrieval itself: the online IR textbook (Stanford)
# and the Wikipedia article on the subject.
DEFAULT_SEEDS = [
    "https://nlp.stanford.edu/IR-book/html/htmledition/irbook.html",
    "https://en.wikipedia.org/wiki/Information_retrieval",
]
CRAWLER_USER_AGENT = (
    "UniPalBot/1.0 (university Information Retrieval course project; educational use)"
)
TOPIC_KEYWORDS = [
    "retrieval", "information", "search", "index", "inverted", "posting",
    "query", "ranking", "rank", "relevance", "tf-idf", "tfidf", "vector",
    "cosine", "term", "token", "stemming", "lemmat", "stop word", "crawl",
    "evaluation", "precision", "recall", "semantic", "embedding", "document",
    "boolean", "scoring", "weighting", "simhash", "duplicate",
]

NORMALIZATION_OPTIONS = {
    "NLTK Lemmatization (WordNet)": "lemma_nltk",
    "spaCy Lemmatization": "lemma_spacy",
    "Porter Stemmer": "stem_porter",
    "Snowball Stemmer": "stem_snowball",
    "Lancaster Stemmer": "stem_lancaster",
}

SEMANTIC_MODELS = {
    "all-MiniLM-L6-v2 (small and fast, English)": "all-MiniLM-L6-v2",
    "paraphrase-multilingual-MiniLM-L12-v2 (50+ languages, includes Arabic)": "paraphrase-multilingual-MiniLM-L12-v2",
    "all-mpnet-base-v2 (larger, more accurate, English)": "all-mpnet-base-v2",
}

METHOD_HYBRID = "Hybrid RRF Fusion"
METHOD_COSINE = "Vector Space Cosine (TF-IDF)"
METHOD_SEMANTIC = "Semantic Search (Sentence Transformers + ChromaDB)"
METHOD_LEXICAL = "Lexical Search (TF-IDF)"


# ==========================================
# 1. إعداد الصفحة والـ CSS المخصص
# ==========================================
st.set_page_config(
    page_title="UniPal | Search Engine",
    page_icon="🎓",
    layout="wide",
)

# تطبيق تنسيقات CSS مخصصة
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: "Plus Jakarta Sans", sans-serif;
        }

        .main-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
            padding: 2.5rem 2rem;
            border-radius: 16px;
            color: white;
            margin-bottom: 2rem;
            box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.3);
        }

        .main-title {
            font-size: 2.2rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 0.5rem;
            background: linear-gradient(90deg, #ffffff, #a5b4fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .main-subtitle {
            color: #94a3b8;
            font-size: 0.95rem;
        }

        .search-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1.2rem;
            transition: all 0.25s ease-in-out;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.02);
        }

        .search-card:hover {
            border-color: #6366f1;
            transform: translateY(-2px);
            box-shadow: 0 12px 20px -5px rgba(99, 102, 241, 0.12);
        }

        .card-title {
            color: #0f172a;
            font-size: 1.15rem;
            font-weight: 600;
            margin-bottom: 0.6rem;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .card-snippet {
            color: #475569;
            font-size: 0.92rem;
            line-height: 1.6;
        }

        .badge-tag {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 0.75rem;
            font-weight: 600;
            margin-right: 6px;
        }

        .badge-category {
            background: #e0e7ff;
            color: #4338ca;
        }

        .badge-score {
            background: #dcfce7;
            color: #15803d;
        }

        .badge-latency {
            background: #f1f5f9;
            color: #475569;
        }

        [data-testid="stSidebar"] {
            background-color: #0f172a;
            color: #f8fafc;
        }

        [data-testid="stSidebar"] * {
            color: #f8fafc !important;
        }

        /* Sidebar form controls: keep them readable on the dark background */
        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] textarea {
            background-color: #1e293b !important;
            color: #f8fafc !important;
            -webkit-text-fill-color: #f8fafc !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stSidebar"] [data-baseweb="input"],
        [data-testid="stSidebar"] [data-baseweb="base-input"],
        [data-testid="stSidebar"] [data-baseweb="textarea"] {
            background-color: #1e293b !important;
            border-color: #334155 !important;
        }

        [data-testid="stSidebar"] button {
            background-color: #4f46e5 !important;
            border: none !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 2. تنزيل حزم NLTK تلقائيًا
# ==========================================
@st.cache_resource
def download_nltk():
    resources = [
        "punkt",
        "punkt_tab",
        "stopwords",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng",
        "wordnet",
    ]

    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass


download_nltk()


@st.cache_resource
def load_spacy_model():
    """Load spaCy's small English model (downloads it on first use)."""
    import spacy

    try:
        return spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except OSError:
        from spacy.cli import download

        download("en_core_web_sm")
        return spacy.load("en_core_web_sm", disable=["parser", "ner"])


# ==========================================
# 3. معالجة النصوص (Text Preprocessor)
# ==========================================
class TextPreprocessor:
    """Tokenization -> stop-word removal -> normalization.

    Normalization can be NLTK lemmatization (default), spaCy lemmatization,
    or one of three stemmers (Porter, Snowball, Lancaster).
    """

    def __init__(self, normalization: str = "lemma_nltk"):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()
        self.porter = PorterStemmer()
        self.snowball = SnowballStemmer("english")
        self.lancaster = LancasterStemmer()
        self.normalization = normalization
        self.spacy_nlp = None
        self.spacy_error = None
        self.warning = None
        self._cache = {}

        if normalization == "lemma_spacy":
            if self.get_spacy() is None:
                self.warning = (
                    f"spaCy is not available ({self.spacy_error}). "
                    "Using NLTK lemmatization instead."
                )
                self.normalization = "lemma_nltk"

    def get_spacy(self):
        if self.spacy_nlp is None and self.spacy_error is None:
            try:
                self.spacy_nlp = load_spacy_model()
            except Exception as exc:
                self.spacy_error = f"{type(exc).__name__}: {exc}"
        return self.spacy_nlp

    def _get_wordnet_pos(self, tag: str):
        if tag.startswith("J"):
            return wordnet.ADJ
        elif tag.startswith("V"):
            return wordnet.VERB
        elif tag.startswith("N"):
            return wordnet.NOUN
        elif tag.startswith("R"):
            return wordnet.ADV
        else:
            return wordnet.NOUN

    # --- step 1: tokenization -------------------------------------------
    def tokenize(self, text: str) -> list[str]:
        if not text or not isinstance(text, str):
            return []
        # Keep English and Arabic letters so both languages can be indexed.
        text_clean = re.sub(r"[^a-zA-Z\u0600-\u06FF\s]", " ", text.lower())
        return re.findall(r"[a-zA-Z]+|[\u0600-\u06FF]+", text_clean)

    # --- step 2: stop-word removal ---------------------------------------
    def remove_stop_words(self, tokens: list[str]) -> list[str]:
        return [
            token for token in tokens
            if re.fullmatch(r"[a-z]+", token) and token not in self.stop_words and len(token) > 2
        ]

    # --- step 3: stemming / lemmatization --------------------------------
    def normalize(self, words: list[str], method: str | None = None) -> list[str]:
        method = method or self.normalization
        if not words:
            return []
        if method == "stem_porter":
            return [self.porter.stem(word) for word in words]
        if method == "stem_snowball":
            return [self.snowball.stem(word) for word in words]
        if method == "stem_lancaster":
            return [self.lancaster.stem(word) for word in words]
        if method == "lemma_spacy" and self.get_spacy() is not None:
            doc = self.spacy_nlp(" ".join(words)[:200000])
            return [token.lemma_.lower() for token in doc if token.text.strip()]
        # default: NLTK lemmatization with POS tags
        pos_tags = nltk.pos_tag(words)
        return [
            self.lemmatizer.lemmatize(word, self._get_wordnet_pos(tag))
            for word, tag in pos_tags
        ]

    def preprocess(self, text: str) -> list[str]:
        if not text or not isinstance(text, str):
            return []
        if text in self._cache:
            return list(self._cache[text])

        tokens = self.tokenize(text)
        english = self.remove_stop_words(tokens)
        arabic = [
            token for token in tokens
            if re.search(r"[\u0600-\u06FF]", token) and len(token) > 1
        ]
        english = self.normalize(english)
        result = english + arabic

        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[text] = result
        return list(result)


# ==========================================
# 4. كاشف التكرار SimHash
# ==========================================
class SimHash:
    def __init__(self, hashbits: int = 64):
        self.hashbits = hashbits

    def _string_hash(self, source: str) -> int:
        return int(hashlib.md5(source.encode("utf-8")).hexdigest(), 16) & (
            (1 << self.hashbits) - 1
        )

    def build_simhash(self, tokens: list[str]) -> int:
        if not tokens:
            return 0

        vector = [0] * self.hashbits

        for token in tokens:
            bitmask = self._string_hash(token)

            for i in range(self.hashbits):
                if (bitmask >> i) & 1:
                    vector[i] += 1
                else:
                    vector[i] -= 1

        fingerprint = 0
        for i in range(self.hashbits):
            if vector[i] >= 0:
                fingerprint |= 1 << i

        return fingerprint

    @staticmethod
    def hamming_distance(h1: int, h2: int) -> int:
        value = h1 ^ h2
        total = 0

        while value:
            total += 1
            value &= value - 1

        return total


# ==========================================
# 5. الزاحف الموجه وتنظيف الضوضاء
# ==========================================
class FocusedCrawler:
    def __init__(
        self,
        preprocessor: TextPreprocessor,
        threshold: int = 3,
    ):
        self.simhash_engine = SimHash()
        self.seen_simhashes = []
        self.threshold = threshold
        self.preprocessor = preprocessor
        self.duplicate_count = 0

    def clean_noise(self, text: str) -> str:
        if "<html" in text.lower():
            soup = BeautifulSoup(text, "html.parser")

            for element in soup(
                ["script", "style", "header", "footer", "nav"]
            ):
                element.extract()

            text = soup.get_text(separator=" ")

        return " ".join(text.split())

    def process(
        self,
        doc_id: str,
        title: str,
        category: str,
        raw_text: str,
    ) -> dict | None:
        clean_text = self.clean_noise(raw_text)
        tokens = self.preprocessor.preprocess(clean_text)

        if len(tokens) < 3:
            return None

        simhash = self.simhash_engine.build_simhash(tokens)

        for existing_hash in self.seen_simhashes:
            if (
                SimHash.hamming_distance(simhash, existing_hash)
                <= self.threshold
            ):
                self.duplicate_count += 1
                return None

        self.seen_simhashes.append(simhash)

        return {
            "doc_id": doc_id,
            "title": title,
            "category": category,
            "text": clean_text,
            "tokens": tokens,
        }


# ==========================================
# 5b. زاحف الويب (Web Crawler)
# ==========================================
class WebCrawler:
    """A small, polite, focused web crawler.

    * URL frontier: one FIFO queue per host, visited round-robin so no site
      is hammered and every seed gets a fair share of the page budget.
    * Politeness: respects robots.txt (including Crawl-delay) and waits
      between two requests to the same host.
    * Focus: links are ranked by how many information-retrieval keywords
      appear in their anchor text / URL, so topical pages are visited first.
    * Output: raw documents (url, title, category, text) that are handed to
      FocusedCrawler for cleaning, tokenization and SimHash de-duplication.
    """

    BINARY_EXTENSIONS = (
        ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
        ".zip", ".gz", ".tar", ".mp3", ".mp4", ".avi", ".css", ".js",
        ".xml", ".json", ".ps", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
    )
    NOISE_SELECTORS = (
        ".mw-editsection", ".reference", ".reflist", ".navbox", ".toc",
        ".mw-references-wrap", ".hatnote", ".metadata", ".sidebar", ".vector-toc",
    )
    MAX_LINKS_PER_PAGE = 15
    MIN_WORDS = 30
    MAX_BYTES = 2_000_000

    def __init__(
        self,
        seeds,
        max_pages: int = 20,
        max_depth: int = 2,
        delay: float = 1.0,
        focus: bool = True,
        keywords=None,
        timeout: int = 10,
        on_event=None,
    ):
        self.seeds = list(seeds)
        self.max_pages = max_pages
        self.max_depth = max_depth
        self.delay = delay
        self.focus = focus
        self.keywords = [k.lower() for k in (keywords or TOPIC_KEYWORDS)]
        self.timeout = timeout
        self.on_event = on_event
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": CRAWLER_USER_AGENT, "Accept": "text/html,application/xhtml+xml"}
        )
        self.log = []
        self.pages = []
        self.stats = {"fetched": 0, "blocked_by_robots": 0, "errors": 0}
        self._robots = {}

    # ---- helpers ---------------------------------------------------------
    def _event(self, message: str):
        self.log.append(message)
        if self.on_event:
            self.on_event(len(self.pages), self.max_pages, message)

    @staticmethod
    def normalize_url(url: str):
        url, _fragment = urldefrag(url.strip())
        parts = urlparse(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            return None
        return parts._replace(netloc=parts.netloc.lower(), path=parts.path or "/").geturl()

    def link_score(self, anchor: str, url: str) -> int:
        text = f"{anchor} {unquote(urlparse(url).path)}".lower()
        text = text.replace("-", " ").replace("_", " ")
        return sum(1 for keyword in self.keywords if keyword in text)

    def _robots_for(self, url: str):
        parts = urlparse(url)
        base = f"{parts.scheme}://{parts.netloc}"
        if base in self._robots:
            return self._robots[base]
        parser = robotparser.RobotFileParser()
        try:
            response = self.session.get(base + "/robots.txt", timeout=self.timeout)
            if response.status_code == 200:
                parser.parse(response.text.splitlines())
                parser.modified()  # without this, can_fetch() always returns False
            elif 400 <= response.status_code < 500:
                parser.allow_all = True
            else:
                parser.disallow_all = True
        except requests.RequestException:
            parser.allow_all = True
        self._robots[base] = parser
        return parser

    def _candidate_links(self, region, base_url: str, host: str):
        found, seen_here = [], set()
        for anchor in region.find_all("a", href=True):
            href = anchor["href"].strip()
            if href.lower().startswith(("mailto:", "javascript:", "tel:")):
                continue
            link = self.normalize_url(urljoin(base_url, href))
            if not link or link in seen_here:
                continue
            parts = urlparse(link)
            if parts.netloc != host or parts.query:
                continue
            if parts.path.lower().endswith(self.BINARY_EXTENSIONS):
                continue
            if "wikipedia.org" in host:
                # keep real articles only (skip Special:, Talk:, File:, Category: ...)
                if not parts.path.startswith("/wiki/") or ":" in parts.path[6:]:
                    continue
                if parts.path == "/wiki/Main_Page":
                    continue
            seen_here.add(link)
            found.append((link, anchor.get_text(" ", strip=True)))
        return found

    def _extract(self, content: bytes, url: str, host: str):
        soup = BeautifulSoup(content, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        region = (
            soup.select_one("#mw-content-text")
            or soup.find("main")
            or soup.find("article")
            or soup.body
            or soup
        )
        links = self._candidate_links(region, url, host)

        for tag in region(["script", "style", "noscript", "header", "footer", "nav", "aside", "form"]):
            tag.decompose()
        for selector in self.NOISE_SELECTORS:
            for tag in region.select(selector):
                tag.decompose()
        text = " ".join(region.get_text(" ", strip=True).split())
        return title or url, text, links

    # ---- main loop ---------------------------------------------------------
    def crawl(self):
        frontier = defaultdict(deque)  # host -> queue of (url, depth)
        seen = set()
        last_request = {}
        stored = set()

        for seed in self.seeds:
            url = self.normalize_url(seed)
            if url and url not in seen:
                seen.add(url)
                frontier[urlparse(url).netloc].append((url, 0))
        if not seen:
            self._event("No valid http(s) seed URL was given.")
            return []

        turn = 0
        attempts = 0
        max_attempts = self.max_pages * 3 + len(seen)
        while len(self.pages) < self.max_pages and attempts < max_attempts:
            hosts = [h for h in frontier if frontier[h]]
            if not hosts:
                break
            host = hosts[turn % len(hosts)]
            turn += 1
            url, depth = frontier[host].popleft()
            attempts += 1

            robots = self._robots_for(url)
            if not robots.can_fetch(CRAWLER_USER_AGENT, url):
                self.stats["blocked_by_robots"] += 1
                self._event(f"robots.txt blocks: {url}")
                continue

            wait = self.delay
            crawl_delay = robots.crawl_delay(CRAWLER_USER_AGENT)
            if crawl_delay:
                wait = max(wait, min(float(crawl_delay), 10.0))
            wait -= time.time() - last_request.get(host, 0.0)
            if wait > 0:
                time.sleep(wait)

            try:
                response = self.session.get(url, timeout=self.timeout)
                last_request[host] = time.time()
            except requests.RequestException as exc:
                last_request[host] = time.time()
                self.stats["errors"] += 1
                self._event(f"Error ({type(exc).__name__}): {url}")
                continue

            content_type = response.headers.get("Content-Type", "").lower()
            if response.status_code != 200:
                self.stats["errors"] += 1
                self._event(f"HTTP {response.status_code}: {url}")
                continue
            if "html" not in content_type:
                self._event(f"Skipped (not HTML): {url}")
                continue
            if len(response.content) > self.MAX_BYTES:
                self._event(f"Skipped (page too large): {url}")
                continue

            final_url = self.normalize_url(response.url) or url
            title, text, links = self._extract(response.content, final_url, host)
            self.stats["fetched"] += 1

            if len(text.split()) >= self.MIN_WORDS and final_url not in stored:
                stored.add(final_url)
                self.pages.append(
                    {
                        "doc_id": final_url,
                        "title": title,
                        "category": f"Web · {host}",
                        "text": text,
                    }
                )
                self._event(f"Crawled (depth {depth}): {title[:70]}")
            else:
                self._event(f"Skipped (too little text): {url}")

            if depth < self.max_depth:
                candidates = [(link, anchor) for link, anchor in links if link not in seen]
                if self.focus:
                    candidates.sort(key=lambda item: -self.link_score(item[1], item[0]))
                for link, _anchor in candidates[: self.MAX_LINKS_PER_PAGE]:
                    seen.add(link)
                    frontier[host].append((link, depth + 1))

        self._event(
            f"Done: {len(self.pages)} pages stored, "
            f"{self.stats['blocked_by_robots']} blocked by robots.txt, "
            f"{self.stats['errors']} errors."
        )
        return self.pages


# ==========================================
# 5c. التضمينات الدلالية وقاعدة المتجهات
# ==========================================
class SemanticIndex:
    """Sentence-Transformers embeddings stored in a ChromaDB collection.

    Every document is split into short chunks (an embedding model only reads
    a few hundred tokens). Each chunk becomes one vector in ChromaDB; at
    search time a document is scored by its best-matching chunk.
    """

    CHUNK_WORDS = 120
    MAX_CHUNKS = 12

    def __init__(self, model_name: str, persist_dir: str = CHROMA_DIR):
        from sentence_transformers import SentenceTransformer
        import chromadb
        from chromadb.config import Settings

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(
            path=persist_dir, settings=Settings(anonymized_telemetry=False)
        )
        self.collection = None
        self.reused = False
        self.doc_store = {}
        self.fingerprint = ""
        try:
            self.dimension = self.model.get_sentence_embedding_dimension()
        except Exception:
            self.dimension = None

    @property
    def collection_name(self) -> str:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", self.model_name)[:40]
        return ("unipal_" + safe).rstrip("_-")

    def _chunks(self, doc: dict) -> list[str]:
        words = doc["text"].split()
        chunks = [
            " ".join(words[start:start + self.CHUNK_WORDS])
            for start in range(0, len(words), self.CHUNK_WORDS)
        ][: self.MAX_CHUNKS]
        return chunks or [doc["title"]]

    def build(self, doc_store: dict, fingerprint: str):
        self.doc_store = doc_store
        self.fingerprint = f"{fingerprint}|{self.CHUNK_WORDS}|{self.MAX_CHUNKS}"
        self._load_or_create()

    def _is_current(self) -> bool:
        """False when this index's collection was deleted or replaced (e.g. by a new crawl)."""
        try:
            return self.client.get_collection(self.collection_name).id == self.collection.id
        except Exception:
            return False

    def _ensure_collection(self):
        """A cached index can outlive its collection: reload or rebuild it when that happens."""
        if self.collection is None or not self._is_current():
            self._load_or_create()

    def _load_or_create(self):
        fingerprint = self.fingerprint
        self.reused = False

        try:
            existing = self.client.get_collection(self.collection_name)
            if (existing.metadata or {}).get("fingerprint") == fingerprint and existing.count() > 0:
                self.collection = existing
                self.reused = True
                return
        except Exception:
            pass

        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

        collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", "fingerprint": fingerprint},
        )

        ids, texts, metadatas = [], [], []
        for doc_id, doc in self.doc_store.items():
            for number, chunk in enumerate(self._chunks(doc)):
                ids.append(f"{doc_id}::chunk{number}")
                texts.append(chunk)
                metadatas.append({"doc_id": doc_id, "chunk": number})

        embeddings = self.model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        if self.dimension is None and len(embeddings):
            self.dimension = len(embeddings[0])

        batch = 256
        for start in range(0, len(ids), batch):
            end = start + batch
            collection.add(
                ids=ids[start:end],
                embeddings=[list(map(float, vec)) for vec in embeddings[start:end]],
                documents=texts[start:end],
                metadatas=metadatas[start:end],
            )
        self.collection = collection

    @property
    def vector_count(self) -> int:
        if self.collection is None:
            return 0
        self._ensure_collection()
        return self.collection.count()

    def search(self, query: str, top_chunks: int = 300) -> list:
        if self.collection is None or not query.strip():
            return []
        self._ensure_collection()
        n_results = min(top_chunks, self.collection.count())
        if n_results == 0:
            return []
        query_vector = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        result = self.collection.query(
            query_embeddings=[list(map(float, query_vector[0]))],
            n_results=n_results,
            include=["metadatas", "distances"],
        )
        best = {}
        for metadata, distance in zip(result["metadatas"][0], result["distances"][0]):
            score = 1.0 - float(distance)  # cosine distance -> cosine similarity
            doc_id = metadata["doc_id"]
            if score > best.get(doc_id, -1.0):
                best[doc_id] = score
        ranked = sorted(best.items(), key=lambda item: item[1], reverse=True)
        return [
            {"doc_id": doc_id, "score": round(score, 4)}
            for doc_id, score in ranked
            if score > 0
        ]


# ==========================================
# 6. محرك البحث المتكامل
# ==========================================
class HybridSearchEngine:
    def __init__(self, normalization: str = "lemma_nltk"):
        self.preprocessor = TextPreprocessor(normalization)
        self.crawler = FocusedCrawler(self.preprocessor)
        self.index = defaultdict(dict)
        self.doc_store = {}
        self.vocabulary = []
        self.doc_vectors = {}
        self.doc_ids = []
        self.doc_matrix = np.zeros((0, 0))
        self.doc_count = 0
        self.idf = {}
        self.fingerprint = ""

    def index_documents(self, raw_docs: list):
        for doc_id, title, category, raw_text in raw_docs:
            doc = self.crawler.process(
                doc_id,
                title,
                category,
                raw_text,
            )

            if not doc:
                continue

            self.doc_store[doc_id] = doc
            self.doc_count += 1

            term_frequencies = defaultdict(int)
            for token in doc["tokens"]:
                term_frequencies[token] += 1

            for term, count in term_frequencies.items():
                self.index[term][doc_id] = count

        self.vocabulary = sorted(self.index.keys())

        for term, postings in self.index.items():
            self.idf[term] = math.log(
                self.doc_count / (len(postings) + 1e-9)
            ) + 1.0

        for doc_id, doc in self.doc_store.items():
            vector = np.zeros(len(self.vocabulary))

            term_frequencies = defaultdict(int)
            for token in doc["tokens"]:
                term_frequencies[token] += 1

            for index, term in enumerate(self.vocabulary):
                if term in term_frequencies:
                    vector[index] = (
                        1 + math.log(term_frequencies[term])
                    ) * self.idf[term]

            norm = np.linalg.norm(vector)
            self.doc_vectors[doc_id] = (
                vector / norm if norm > 0 else vector
            )

        # Matrix form (documents x terms) used for fast cosine similarity.
        self.doc_ids = list(self.doc_vectors)
        if self.doc_ids:
            self.doc_matrix = np.vstack([self.doc_vectors[d] for d in self.doc_ids])

        # Fingerprint of the indexed collection (used to cache embeddings).
        digest = hashlib.md5()
        for doc_id in sorted(self.doc_store):
            digest.update(doc_id.encode("utf-8"))
            digest.update(self.doc_store[doc_id]["text"].encode("utf-8"))
        self.fingerprint = digest.hexdigest()

    def search_lexical(self, query: str) -> list:
        query_tokens = self.preprocessor.preprocess(query)
        scores = defaultdict(float)

        for term in query_tokens:
            if term in self.index:
                term_idf = self.idf.get(term, 1.0)

                for doc_id, doc_tf in self.index[term].items():
                    scores[doc_id] += (
                        1 + math.log(doc_tf)
                    ) * term_idf

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            {"doc_id": doc_id, "score": round(score, 4)}
            for doc_id, score in ranked
        ]

    def search_cosine(self, query: str) -> list:
        """Vector space model: TF-IDF vectors compared with cosine similarity."""
        query_tokens = self.preprocessor.preprocess(query)
        query_vector = np.zeros(len(self.vocabulary))
        query_tf = defaultdict(int)

        for token in query_tokens:
            query_tf[token] += 1

        for index, term in enumerate(self.vocabulary):
            if term in query_tf:
                query_vector[index] = (
                    1 + math.log(query_tf[term])
                ) * self.idf.get(term, 1.0)

        query_norm = np.linalg.norm(query_vector)
        if query_norm > 0:
            query_vector = query_vector / query_norm

        if not self.doc_ids or query_norm == 0:
            return []

        similarities = cosine_similarity(query_vector.reshape(1, -1), self.doc_matrix)[0]
        scores = {
            doc_id: float(similarity)
            for doc_id, similarity in zip(self.doc_ids, similarities)
            if similarity > 0
        }

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            {"doc_id": doc_id, "score": round(score, 4)}
            for doc_id, score in ranked
        ]

    def search_hybrid_rrf(self, query: str, k: int = 60, extra_rankings=None) -> list:
        """Reciprocal Rank Fusion of the keyword ranking, the TF-IDF cosine
        ranking and (when available) the semantic ranking."""
        rankings = [self.search_lexical(query), self.search_cosine(query)]
        rankings.extend(extra_rankings or [])
        rrf_scores = defaultdict(float)

        for ranking in rankings:
            for rank, result in enumerate(ranking, start=1):
                rrf_scores[result["doc_id"]] += 1.0 / (k + rank)

        ranked = sorted(
            rrf_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        results = []
        for doc_id, rrf_score in ranked:
            doc_info = self.doc_store[doc_id]
            results.append(
                {
                    "doc_id": doc_id,
                    "title": doc_info["title"],
                    "category": doc_info["category"],
                    "score": round(rrf_score, 5),
                    "snippet": doc_info["text"][:280] + "...",
                }
            )

        return results


# ==========================================
# 7. محمل ملفات المحاضرات (PDF Loader)
# ==========================================
def load_pdf_lectures():
    dataset = []
    pdf_files = [
        filename
        for filename in os.listdir(".")
        if filename.lower().endswith(".pdf")
    ]

    if pdf_files and HAS_PYPDF:
        for pdf_file in pdf_files:
            try:
                reader = pypdf.PdfReader(pdf_file)

                for page_num, page in enumerate(reader.pages, start=1):
                    text = page.extract_text()

                    if text and len(text.strip()) > 40:
                        doc_id = f"{pdf_file}_p{page_num}"
                        title = f"{pdf_file} — Page {page_num}"
                        dataset.append(
                            (doc_id, title, "Lecture Material", text)
                        )
            except Exception:
                pass

    if not dataset:
        dataset = [
            (
                "doc_1",
                "Vector Space Models & Information Retrieval",
                "Lecture 2",
                "Researchers analyze vector space models and tf-idf "
                "weighting algorithms to optimize rank and search "
                "effectiveness in IR systems.",
            ),
            (
                "doc_2",
                "Web Crawling Architecture and URL Frontier",
                "Lecture 4",
                "Web crawlers manage URL frontier queues using "
                "breadth-first search BFS strategies to collect web pages "
                "and check robots.txt politeness.",
            ),
            (
                "doc_3",
                "SimHash Duplicate Detection Algorithm",
                "Lecture 5",
                "SimHash and hamming distance fingerprints detect "
                "near-duplicate documents and clean web noise from HTML "
                "content efficiently.",
            ),
            (
                "doc_4",
                "Lemmatization and Text Preprocessing Pipelines",
                "Lecture 3",
                "Text transformation pipelines apply tokenization, "
                "stop-words removal, POS tagging, and lemmatization to "
                "prepare text for indexing.",
            ),
        ]

    return dataset


def load_crawled_records() -> list:
    """Pages saved by the web crawler (JSON file next to this script)."""
    if not os.path.exists(CRAWL_CACHE_FILE):
        return []
    try:
        with open(CRAWL_CACHE_FILE, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return []


def save_crawled_records(records: list):
    with open(CRAWL_CACHE_FILE, "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=1)


def load_crawled_pages() -> list:
    return [
        (r["doc_id"], r["title"], r["category"], r["text"])
        for r in load_crawled_records()
    ]


def crawl_stamp() -> float:
    return os.path.getmtime(CRAWL_CACHE_FILE) if os.path.exists(CRAWL_CACHE_FILE) else 0.0


@st.cache_resource(max_entries=3)
def init_engine(normalization: str, stamp: float):
    # `stamp` only changes the cache key: a new crawl rebuilds the index.
    engine = HybridSearchEngine(normalization)
    documents = load_pdf_lectures() + load_crawled_pages()
    engine.index_documents(documents)
    return engine


@st.cache_resource(
    max_entries=2,
    show_spinner="Loading the embedding model and building the ChromaDB index "
    "(the first run downloads the model)...",
)
def build_semantic_index(model_name: str, fingerprint: str, _engine):
    index = SemanticIndex(model_name)
    index.build(_engine.doc_store, fingerprint)
    return index


@st.cache_resource(max_entries=3)
def build_term_document_matrices(_engine, fingerprint: str):
    """Term-document matrices (scikit-learn) from the already preprocessed tokens."""
    doc_ids = list(_engine.doc_store)
    token_lists = [_engine.doc_store[d]["tokens"] for d in doc_ids]
    identity = lambda tokens: tokens  # the tokens are already preprocessed
    count_vectorizer = CountVectorizer(analyzer=identity)
    counts = count_vectorizer.fit_transform(token_lists).tocsr()  # documents x terms
    tfidf = TfidfVectorizer(analyzer=identity).fit_transform(token_lists).tocsr()
    terms = list(count_vectorizer.get_feature_names_out())
    return doc_ids, terms, counts, tfidf


# ==========================================
# 7b. مقاييس التقييم (Evaluation metrics)
# ==========================================
def average_precision(ranked_ids: list, relevant: set) -> float:
    hits, total = 0, 0.0
    for position, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / position
    return total / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked_ids: list, relevant: set) -> float:
    for position, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked_ids: list, relevant: set, k: int) -> float:
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, doc_id in enumerate(ranked_ids[:k], start=1)
        if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def compute_metrics(ranked_ids: list, relevant: set, k: int) -> dict:
    hits = len(set(ranked_ids[:k]) & relevant)
    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ap": average_precision(ranked_ids, relevant),
        "rr": reciprocal_rank(ranked_ids, relevant),
        "ndcg": ndcg_at_k(ranked_ids, relevant, k),
        "hits": hits,
    }


# ==========================================
# 8. واجهة التفاعل (Header & Sidebar UI)
# ==========================================
if "search_history" not in st.session_state:
    st.session_state.search_history = []
if "favorite_docs" not in st.session_state:
    st.session_state.favorite_docs = set()
if "semantic_failures" not in st.session_state:
    st.session_state.semantic_failures = {}
if "crawl_report" not in st.session_state:
    st.session_state.crawl_report = None
if "eval_testset" not in st.session_state:
    st.session_state.eval_testset = []

# Sidebar layout (filled in below): metrics, settings, crawler.
sidebar_metrics = st.sidebar.container()
sidebar_settings = st.sidebar.expander("⚙️ Text processing & semantic model", expanded=False)
sidebar_crawler = st.sidebar.expander("🌐 Web crawler", expanded=False)

with sidebar_settings:
    normalization_label = st.selectbox(
        "Normalization (stemming / lemmatization)",
        list(NORMALIZATION_OPTIONS),
        index=0,
        help="How words are reduced to a base form before indexing. Changing it rebuilds the index.",
    )
    normalization = NORMALIZATION_OPTIONS[normalization_label]
    semantic_available = HAS_SENTENCE_TRANSFORMERS and HAS_CHROMA
    use_semantic = st.checkbox(
        "Enable semantic search (Sentence Transformers + ChromaDB)",
        value=semantic_available,
        disabled=not semantic_available,
    )
    if not semantic_available:
        st.caption("Install `sentence-transformers` and `chromadb` to enable semantic search.")
    model_label = st.selectbox(
        "Pretrained embedding model",
        list(SEMANTIC_MODELS),
        index=0,
        disabled=not use_semantic,
        help="Downloaded from the Hugging Face hub the first time it is used.",
    )
    semantic_model_name = SEMANTIC_MODELS[model_label]

with sidebar_crawler:
    st.caption("Downloads real web pages, cleans them, and adds them to the search index.")
    seeds_text = st.text_area(
        "Seed URLs (one per line)",
        value="\n".join(DEFAULT_SEEDS),
        height=110,
    )
    crawl_col_a, crawl_col_b = st.columns(2)
    crawl_max_pages = crawl_col_a.number_input("Max pages", min_value=1, max_value=100, value=20, step=5)
    crawl_max_depth = crawl_col_b.number_input("Max depth", min_value=0, max_value=4, value=2)
    crawl_delay = st.slider("Delay between requests to one site (seconds)", 0.5, 5.0, 1.0, 0.5)
    crawl_focus = st.checkbox("Focused crawling (information-retrieval links first)", value=True)
    start_crawl = st.button("🚀 Start crawling", width="stretch")
    clear_crawl = st.button("🗑️ Clear crawled pages", width="stretch")
    crawl_feedback = st.container()

    if clear_crawl:
        if os.path.exists(CRAWL_CACHE_FILE):
            os.remove(CRAWL_CACHE_FILE)
        st.session_state.crawl_report = None
        st.rerun()

    if start_crawl:
        seed_urls = [line.strip() for line in seeds_text.splitlines() if line.strip()]
        with crawl_feedback:
            progress_bar = st.progress(0.0, text="Starting...")
            status_line = st.empty()

            def on_crawl_event(done, total, message):
                progress_bar.progress(min(done / total, 1.0), text=f"{done}/{total} pages")
                status_line.caption(message[:110])

            web_crawler = WebCrawler(
                seed_urls,
                max_pages=int(crawl_max_pages),
                max_depth=int(crawl_max_depth),
                delay=float(crawl_delay),
                focus=crawl_focus,
                on_event=on_crawl_event,
            )
            new_pages = web_crawler.crawl()

        if new_pages:
            merged = {record["doc_id"]: record for record in load_crawled_records()}
            for record in new_pages:
                merged[record["doc_id"]] = record
            save_crawled_records(list(merged.values()))
        st.session_state.crawl_report = {
            "pages": len(new_pages),
            "log": web_crawler.log[-40:],
            "stats": dict(web_crawler.stats),
        }
        if new_pages:
            st.rerun()

    report = st.session_state.crawl_report
    if report:
        if report["pages"]:
            st.success(f"Crawled {report['pages']} pages and added them to the index.")
        else:
            st.warning("No pages were crawled. Check the seed URLs and your internet connection.")
        with st.expander("Crawl log"):
            st.code("\n".join(report["log"]), language=None)

engine = init_engine(normalization, crawl_stamp())

# --- semantic index (embeddings in ChromaDB) --------------------------------
semantic = None
semantic_error = None
if use_semantic and semantic_available:
    semantic_key = f"{semantic_model_name}|{engine.fingerprint}"
    if semantic_key not in st.session_state.semantic_failures:
        try:
            semantic = build_semantic_index(semantic_model_name, engine.fingerprint, engine)
        except Exception as exc:
            st.session_state.semantic_failures[semantic_key] = f"{type(exc).__name__}: {exc}"
    semantic_error = st.session_state.semantic_failures.get(semantic_key)

with sidebar_settings:
    if engine.preprocessor.warning:
        st.warning(engine.preprocessor.warning)
    if semantic is not None:
        st.caption(
            f"✅ ChromaDB collection `{semantic.collection_name}`: "
            f"{semantic.vector_count} vectors"
            + (f" · {semantic.dimension} dimensions" if semantic.dimension else "")
            + (" (loaded from disk)" if semantic.reused else "")
        )
    if semantic_error:
        st.warning(f"Semantic search is off: {semantic_error}")
        if st.button("Retry semantic setup"):
            st.session_state.semantic_failures.pop(semantic_key, None)
            st.rerun()

st.markdown(
    """
    <div class="main-header">
        <div class="main-title">🎓 UniPal</div>
        <div class="main-subtitle">
            Academic search with web crawling, keyword, vector-space and semantic ranking, and duplicate detection
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

categories = sorted({doc["category"] for doc in engine.doc_store.values()})
web_pages_indexed = sum(1 for doc in engine.doc_store.values() if doc["category"].startswith("Web"))
with sidebar_metrics:
    st.markdown("### 📊 Index Metrics")
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Indexed Pages", engine.doc_count)
    metric_col2.metric("Vocabulary Terms", len(engine.vocabulary))
    st.metric("SimHash Duplicates Filtered", engine.crawler.duplicate_count)
    metric_col3, metric_col4 = st.columns(2)
    metric_col3.metric("Web Pages Crawled", web_pages_indexed)
    metric_col4.metric("Vectors in ChromaDB", semantic.vector_count if semantic is not None else 0)
    st.metric("Lecture Categories", len(categories))
    st.caption(
        "Index uses TF-IDF, cosine similarity, sentence embeddings (ChromaDB), "
        "RRF fusion, and SimHash deduplication."
    )

    with st.expander("📚 Indexed categories", expanded=False):
        for category in categories:
            st.write(f"• {category}")

ALL_METHODS = [METHOD_LEXICAL, METHOD_COSINE]
if semantic is not None:
    ALL_METHODS.append(METHOD_SEMANTIC)
ALL_METHODS.append(METHOD_HYBRID)

query = st.text_input(
    "🔍 Search Lectures & Academic Materials",
    placeholder="Try: vector space model, simhash, or a phrase",
)

mode_col, method_col, count_col = st.columns([1, 2, 1])
with mode_col:
    query_type = st.radio("Search type", ["Any words", "Exact phrase"], horizontal=False)
with method_col:
    search_mode = st.selectbox(
        "Retrieval method",
        [METHOD_HYBRID, METHOD_COSINE]
        + ([METHOD_SEMANTIC] if semantic is not None else [])
        + [METHOD_LEXICAL],
    )
with count_col:
    max_results = st.selectbox("Maximum results", [5, 10, 20, 50], index=1)

filter_col, compare_col = st.columns([2, 1])
with filter_col:
    selected_categories = st.multiselect("Filter by category", categories, default=categories)
with compare_col:
    compare_methods = st.checkbox("Compare all retrieval methods", value=False)

expand_query = st.checkbox(
    "Suggest related English terms (WordNet)",
    help="Adds a few synonyms to broaden word searches. Disabled for exact phrase searches.",
)
if query_type == "Exact phrase" and expand_query:
    st.caption("Related-term expansion is turned off for exact phrase searches.")


def expand_with_wordnet(raw_query: str) -> tuple[str, list[str]]:
    base_terms = engine.preprocessor.preprocess(raw_query)
    additions = []
    for term in base_terms:
        try:
            for synset in wordnet.synsets(term)[:2]:
                for lemma in synset.lemma_names()[:2]:
                    candidate = lemma.replace("_", " ").lower()
                    if candidate != term and candidate not in additions:
                        additions.append(candidate)
                    if len(additions) >= 4:
                        break
                if len(additions) >= 4:
                    break
        except LookupError:
            break
    return raw_query + (" " + " ".join(additions) if additions else ""), additions


def phrase_matches(text: str, phrase: str) -> bool:
    normalize = lambda value: " ".join(re.findall(r"[\w]+", value.casefold()))
    normalized_phrase = normalize(phrase)
    return bool(normalized_phrase) and normalized_phrase in normalize(text)


def results_for(method: str, search_query: str) -> list:
    if method == METHOD_HYBRID:
        extra = [semantic.search(search_query)] if semantic is not None else []
        raw = engine.search_hybrid_rrf(search_query, extra_rankings=extra)
    elif method == METHOD_SEMANTIC and semantic is not None:
        raw = semantic.search(search_query)
    elif method == METHOD_COSINE:
        raw = engine.search_cosine(search_query)
    else:
        raw = engine.search_lexical(search_query)
    results = []
    for item in raw:
        doc = engine.doc_store[item["doc_id"]]
        results.append({
            "doc_id": item["doc_id"],
            "title": doc["title"],
            "category": doc["category"],
            "score": item["score"],
            "snippet": doc["text"][:420] + ("…" if len(doc["text"]) > 420 else ""),
            "text": doc["text"],
        })
    return results


def highlight_text(text: str, terms: list[str]) -> str:
    escaped = html.escape(text)
    valid_terms = sorted({term for term in terms if len(term) > 1}, key=len, reverse=True)
    if not valid_terms:
        return escaped
    pattern = re.compile(r"(" + "|".join(re.escape(term) for term in valid_terms) + r")", re.IGNORECASE)
    return pattern.sub(r"<mark>\1</mark>", escaped)


st.markdown("---")
if query.strip():
    start_time = time.time()
    effective_query = query.strip()
    expanded_terms = []
    if expand_query and query_type == "Any words":
        effective_query, expanded_terms = expand_with_wordnet(effective_query)
        if expanded_terms:
            st.caption("Related terms added: " + ", ".join(expanded_terms))

    if query_type == "Exact phrase":
        all_results = []
        for doc_id, doc in engine.doc_store.items():
            if phrase_matches(doc["text"], query):
                all_results.append({
                    "doc_id": doc_id,
                    "title": doc["title"],
                    "category": doc["category"],
                    "score": 1.0,
                    "snippet": doc["text"][:420] + ("…" if len(doc["text"]) > 420 else ""),
                    "text": doc["text"],
                    "matched_terms": [query],
                })
        st.caption("Exact phrase mode requires the full phrase to appear on the page in the same order.")
    else:
        all_results = results_for(search_mode, effective_query)
        query_terms = engine.preprocessor.preprocess(query)
        for item in all_results:
            item["matched_terms"] = [
                term for term in query_terms
                if term in engine.preprocessor.preprocess(item["text"])
            ]

    all_results = [item for item in all_results if item["category"] in selected_categories]
    latency = round((time.time() - start_time) * 1000, 2)

    if compare_methods and query_type == "Any words":
        st.markdown("### ⚖️ Compare retrieval methods")
        comparison_rows = []
        for method in ALL_METHODS:
            method_results = results_for(method, effective_query)
            method_results = [item for item in method_results if item["category"] in selected_categories]
            comparison_rows.append({
                "Method": method,
                "Results": len(method_results),
                "Top result": method_results[0]["title"] if method_results else "No match",
                "Top score": method_results[0]["score"] if method_results else "—",
                "Top 3": " | ".join(item["title"][:40] for item in method_results[:3]) or "—",
            })
        st.dataframe(comparison_rows, width="stretch", hide_index=True)

    st.markdown(f"### Found {len(all_results)} results · {latency} ms")
    if all_results:
        shown_results = all_results[:max_results]
        export_buffer = io.StringIO()
        writer = csv.DictWriter(export_buffer, fieldnames=["title", "category", "score", "snippet"])
        writer.writeheader()
        for item in shown_results:
            writer.writerow({key: item[key] for key in ["title", "category", "score", "snippet"]})
        st.download_button(
            "⬇️ Download results as CSV",
            data=export_buffer.getvalue().encode("utf-8-sig"),
            file_name="unipal_results.csv",
            mime="text/csv",
        )
        if query.strip() not in st.session_state.search_history:
            st.session_state.search_history.insert(0, query.strip())
            st.session_state.search_history = st.session_state.search_history[:8]

        for result in shown_results:
            with st.container(border=True):
                st.markdown(f"### 📄 {result['title']}")
                st.caption(f"{result['category']} · Relevance score: {result['score']}")
                if result["doc_id"].startswith("http"):
                    st.markdown(f"[{result['doc_id']}]({result['doc_id']})")
                if result["matched_terms"]:
                    st.caption("Matched: " + ", ".join(result["matched_terms"]))
                st.markdown(highlight_text(result["snippet"], result["matched_terms"]), unsafe_allow_html=True)
                favorite_label = "★ Saved" if result["doc_id"] in st.session_state.favorite_docs else "☆ Save"
                if st.button(favorite_label, key=f"fav_{result['doc_id']}"):
                    if result["doc_id"] in st.session_state.favorite_docs:
                        st.session_state.favorite_docs.remove(result["doc_id"])
                    else:
                        st.session_state.favorite_docs.add(result["doc_id"])
                    st.rerun()
    else:
        st.info("No matching pages found. Try Any words, remove a filter, or check the phrase spelling.")

with st.expander("🕘 Recent searches and saved pages"):
    if st.session_state.search_history:
        st.write("Recent searches: " + " · ".join(st.session_state.search_history))
    else:
        st.caption("Your searches will appear here during this session.")
    if st.session_state.favorite_docs:
        for doc_id in sorted(st.session_state.favorite_docs):
            doc = engine.doc_store.get(doc_id)
            if doc:
                st.write(f"★ {doc['title']} — {doc['category']}")
    else:
        st.caption("No saved pages yet.")


# ==========================================
# 9. مختبر معالجة النصوص (Text preprocessing lab)
# ==========================================
with st.expander("🔬 Text preprocessing lab (tokenization, stop words, stemming, lemmatization)"):
    st.caption(
        "Type a sentence to see each step of the pipeline and compare the three stemmers "
        "with the two lemmatizers."
    )
    lab_text = st.text_input(
        "Sentence",
        value="Researchers are indexing and retrieving documents quickly",
        key="lab_text",
    )
    lab_tokens = engine.preprocessor.tokenize(lab_text)
    lab_words = engine.preprocessor.remove_stop_words(lab_tokens)
    st.write("**1. Tokens:** " + (", ".join(lab_tokens) or "—"))
    st.write("**2. After stop-word removal:** " + (", ".join(lab_words) or "—"))
    if lab_words:
        lab_columns = {
            "Token": lab_words,
            "Porter": engine.preprocessor.normalize(lab_words, "stem_porter"),
            "Snowball": engine.preprocessor.normalize(lab_words, "stem_snowball"),
            "Lancaster": engine.preprocessor.normalize(lab_words, "stem_lancaster"),
            "Lemma (NLTK)": engine.preprocessor.normalize(lab_words, "lemma_nltk"),
        }
        if HAS_SPACY and engine.preprocessor.get_spacy() is not None:
            spacy_lemmas = engine.preprocessor.normalize(lab_words, "lemma_spacy")
            if len(spacy_lemmas) == len(lab_words):
                lab_columns["Lemma (spaCy)"] = spacy_lemmas
        else:
            st.caption("spaCy is not installed, so its column is hidden (`python -m spacy download en_core_web_sm`).")
        st.markdown("**3. Stemming and lemmatization**")
        st.dataframe(pd.DataFrame(lab_columns), width="stretch", hide_index=True)


# ==========================================
# 10. تمثيل المستندات (Term-Document Matrix & Inverted Index)
# ==========================================
with st.expander("📐 Term-Document Matrix and Inverted Index"):
    st.caption(
        "Each document becomes a vector of numbers (one value per term). Putting all vectors side by "
        "side gives the term-document matrix: rows are terms, columns are documents."
    )
    matrix_doc_ids, matrix_terms, matrix_counts, matrix_tfidf = build_term_document_matrices(
        engine, engine.fingerprint
    )
    matrix_titles = {
        doc_id: f"D{number}: {engine.doc_store[doc_id]['title'][:30]}"
        for number, doc_id in enumerate(matrix_doc_ids, start=1)
    }
    zero_share = 100 * (1 - matrix_counts.nnz / max(matrix_counts.shape[0] * matrix_counts.shape[1], 1))
    st.write(
        f"**Full matrix:** {len(matrix_terms):,} terms × {len(matrix_doc_ids):,} documents "
        f"({zero_share:.1f}% of the cells are zero)"
    )
    chosen_docs = st.multiselect(
        "Documents (columns)",
        matrix_doc_ids,
        default=matrix_doc_ids[:5],
        format_func=lambda doc_id: matrix_titles[doc_id],
        key="tdm_docs",
    )
    tdm_col1, tdm_col2, tdm_col3 = st.columns([2, 2, 1])
    matrix_kind = tdm_col1.radio(
        "Values",
        ["Term frequency (counts)", "TF-IDF weights"],
        horizontal=True,
        key="tdm_kind",
    )
    term_text = tdm_col2.text_input(
        "Terms (rows), comma separated. Leave empty for the most frequent terms.",
        key="tdm_terms",
    )
    term_limit = tdm_col3.number_input("Max terms", min_value=3, max_value=50, value=15, key="tdm_limit")
    if chosen_docs:
        rows_idx = [matrix_doc_ids.index(doc_id) for doc_id in chosen_docs]
        term_position = {term: i for i, term in enumerate(matrix_terms)}
        if term_text.strip():
            wanted = engine.preprocessor.preprocess(term_text)
            shown_terms = [t for t in dict.fromkeys(wanted) if t in term_position]
        else:
            totals = np.asarray(matrix_counts[rows_idx].sum(axis=0)).ravel()
            order = np.argsort(-totals)[: int(term_limit)]
            shown_terms = [matrix_terms[i] for i in order if totals[i] > 0]
        if shown_terms:
            source = matrix_counts if matrix_kind.startswith("Term") else matrix_tfidf
            values = source[rows_idx][:, [term_position[t] for t in shown_terms]].toarray().T
            matrix_frame = pd.DataFrame(
                values if matrix_kind.startswith("Term") else values.round(3),
                index=shown_terms,
                columns=[matrix_titles[doc_id] for doc_id in chosen_docs],
            )
            st.dataframe(matrix_frame, width="stretch")
            if not matrix_kind.startswith("Term"):
                st.caption("TF-IDF weights computed with scikit-learn (smoothed IDF, L2-normalized).")
        else:
            st.info("None of those terms occur in the selected documents.")

    st.markdown("**Inverted index lookup** (term → documents that contain it)")
    lookup_text = st.text_input("Term", key="inverted_lookup")
    for looked_up in list(dict.fromkeys(engine.preprocessor.preprocess(lookup_text)))[:3]:
        postings = engine.index.get(looked_up)
        if postings:
            st.write(f"`{looked_up}` appears in {len(postings)} document(s) (IDF = {engine.idf[looked_up]:.3f})")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Document": engine.doc_store[doc_id]["title"][:70], "Term frequency": tf}
                        for doc_id, tf in sorted(postings.items(), key=lambda item: -item[1])
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.write(f"`{looked_up}` is not in the index.")


# ==========================================
# 11. تقييم النظام (Evaluation)
# ==========================================
with st.expander("🧪 Evaluate retrieval quality"):
    st.caption(
        "Select which indexed pages are relevant to a test query. The app compares Precision, Recall, F1 "
        "and NDCG at the selected cutoff, plus Average Precision and Reciprocal Rank. "
        "Add several queries to the test set to get MAP and MRR."
    )
    eval_query = st.text_input("Evaluation query", key="eval_query")
    doc_labels = {
        doc_id: f"{doc['title']} ({doc['category']})"
        for doc_id, doc in engine.doc_store.items()
    }
    relevant_ids = st.multiselect(
        "Mark relevant pages (ground truth)",
        options=list(doc_labels),
        format_func=lambda doc_id: doc_labels[doc_id],
        key="eval_relevant_ids",
    )
    eval_k = st.selectbox("Evaluate top results", [5, 10, 20], key="eval_k")

    def ranked_ids_for(method: str, text: str) -> list:
        return [item["doc_id"] for item in results_for(method, text)]

    button_col1, button_col2, button_col3 = st.columns(3)
    calculate = button_col1.button(
        "Calculate evaluation metrics",
        disabled=not eval_query.strip() or not relevant_ids,
    )
    add_to_testset = button_col2.button(
        "➕ Add this query to the test set",
        disabled=not eval_query.strip() or not relevant_ids,
    )
    clear_testset = button_col3.button(
        "Clear test set",
        disabled=not st.session_state.eval_testset,
    )

    if add_to_testset:
        st.session_state.eval_testset.append(
            {"query": eval_query.strip(), "relevant": list(relevant_ids)}
        )
    if clear_testset:
        st.session_state.eval_testset = []
        st.rerun()

    if calculate:
        metrics = []
        for method in ALL_METHODS:
            scores = compute_metrics(ranked_ids_for(method, eval_query), set(relevant_ids), eval_k)
            metrics.append({
                "Method": method,
                f"Precision@{eval_k}": round(scores["precision"], 3),
                f"Recall@{eval_k}": round(scores["recall"], 3),
                f"F1@{eval_k}": round(scores["f1"], 3),
                f"NDCG@{eval_k}": round(scores["ndcg"], 3),
                "Average Precision": round(scores["ap"], 3),
                "Reciprocal Rank": round(scores["rr"], 3),
                "Relevant retrieved": f"{scores['hits']}/{len(relevant_ids)}",
            })
        st.dataframe(metrics, width="stretch", hide_index=True)

    testset = [
        {"query": entry["query"], "relevant": [d for d in entry["relevant"] if d in engine.doc_store]}
        for entry in st.session_state.eval_testset
    ]
    testset = [entry for entry in testset if entry["relevant"]]
    if testset:
        st.markdown(f"**Test set: {len(testset)} queries**  ·  " + "  ·  ".join(f"“{e['query']}”" for e in testset))
        summary = []
        for method in ALL_METHODS:
            per_query = [
                compute_metrics(ranked_ids_for(method, entry["query"]), set(entry["relevant"]), eval_k)
                for entry in testset
            ]
            mean = lambda key: sum(item[key] for item in per_query) / len(per_query)
            summary.append({
                "Method": method,
                "MAP": round(mean("ap"), 3),
                "MRR": round(mean("rr"), 3),
                f"Mean NDCG@{eval_k}": round(mean("ndcg"), 3),
                f"Mean P@{eval_k}": round(mean("precision"), 3),
                f"Mean R@{eval_k}": round(mean("recall"), 3),
                f"Mean F1@{eval_k}": round(mean("f1"), 3),
            })
        st.dataframe(summary, width="stretch", hide_index=True)