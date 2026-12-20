# 🛡️ SENTINEL — Cyber Security Search Engine

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence%20Transformers-MiniLM--L6--v2-FF6F00?style=for-the-badge)
![Domain](https://img.shields.io/badge/Domain-Cyber%20Security-0D2B33?style=for-the-badge)

**A modern Information Retrieval (IR) search engine combining Lexical (TF-IDF / BM25), Boolean, Semantic, and Hybrid retrieval over a curated Cyber Security knowledge base.**

</div>

---

## 📖 Project Overview

**SENTINEL** is an end-to-end Information Retrieval system developed for the **Information Retrieval (IR) Course**. It crawls cyber-security articles from Wikipedia, processes and indexes the text from scratch, and serves an interactive web interface where users can switch seamlessly between **Hybrid**, **Keyword**, **Semantic**, and **Boolean** search modes.

- **Project Title:** SENTINEL – Cyber Security Search Engine
- **Project Domain:** Cyber Security

---

## 👥 Team Members

| # | Name (Arabic) |
| :-: | :--- |
| 1 | زياد محمد خيري علي |
| 2 | عبدالرحمن محمود سيد موسي |
| 3 | انس محمد اسماعيل الطاهر |
| 4 | زياد جمال حمدان جودة |
| 5 | عمر سيد احمد صالحين |
| 6 | احمد ربيع محمد عثمان |
| 7 | أحمد محمد حسيني حسين |
| 8 | شاهر جمال محمد اسماعيل |

---

## ✨ Key Features

- **🕷️ Web Crawling:** Automatically collects and cleans cyber-security articles from Wikipedia using `requests` and `BeautifulSoup`, storing them as `.txt` files and `documents.json`.
- **🧹 Text Preprocessing:** Lowercase regex tokenization, stop-word removal, and `SnowballStemmer`, saving intermediate `Tokens/` and `Stems/` directories.
- **🗂️ Indexing & Matrix Representation:** Builds an **Inverted Index** (`term -> {doc_id: tf}`) and a binary **Term-Document Matrix** (`term_document_matrix.csv`).
- **🔎 Four Search Modes (via Web UI & CLI):**
  - **Hybrid Search (Default):** Combines `70%` normalized Semantic similarity + `30%` normalized Keyword score.
  - **Keyword Search:** TF-IDF with Cosine Similarity (and **BM25** option).
  - **Semantic Search:** Passage chunking with `sentence-transformers/all-MiniLM-L6-v2` embeddings cached locally in `embeddings.npz`.
  - **Boolean Retrieval:** Full parser supporting `AND`, `OR`, `NOT`, and parentheses `( )`.
- **📊 Comprehensive Evaluation:** Evaluates retrieval quality across **14 test queries** using **Precision@k**, **Recall@k**, **F1-Score**, **NDCG@5**, **MAP**, and **MRR**, comparing Keyword, Semantic, and Hybrid approaches.
- **⚙️ Optimization:** Automatically benchmarks 5 preprocessing/scoring configurations and saves the best-performing setup to `best_config.json`.
- **🌐 Modern Web Interface:** FastAPI backend paired with a responsive dark-themed dashboard (`static/index.html`) featuring real-time index stats, search mode switching, highlighted snippets, score bars, and a radar scanning animation.

---

## 🛠️ Technologies & Tools Used

- **Language:** Python
- **Web Crawling:** `requests`, `BeautifulSoup4`
- **NLP & Preprocessing:** `NLTK` (`stopwords`, `SnowballStemmer`)
- **Vectorization & Math:** `NumPy`, TF-IDF, Cosine Similarity, BM25
- **Semantic Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Web Interface & API:** `FastAPI`, `Uvicorn`, HTML5 / CSS3 / JavaScript

---

## 📂 Project Structure

```text
Team-Sentinel/
├── README.md
├── requirements.txt
├── main.py                  # Full IR pipeline (crawl, build, search, evaluate, optimize, serve)
├── static/
│   └── index.html           # Interactive dark-themed search interface
└── data/                    # Generated automatically after running the pipeline
    ├── Documents/           # Raw crawled .txt articles
    ├── Tokens/              # Tokenized text (stop words removed)
    ├── Stems/               # Stemmed text
    ├── documents.json
    ├── inverted_index.json
    ├── term_document_matrix.csv
    ├── tfidf_vectors.json
    ├── embeddings.npz
    ├── evaluation_results.json
    └── best_config.json