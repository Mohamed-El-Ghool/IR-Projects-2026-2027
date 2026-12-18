# Sentinel Cyber-Security Information Retrieval

## Team

- Team Name: Sentinel
- Project: Cyber-Security Information Retrieval

## Project description

Sentinel is an Information Retrieval project that collects cyber-security documents from Wikipedia, applies preprocessing, builds an inverted index and a term-document matrix, and ranks search results using TF-IDF/cosine similarity or BM25. It also supports optional semantic search using Sentence Transformers and includes a small local search interface.

## Project structure

```text
Team-Sentinel/
├── README.md
├── requirements.txt
└── src/
    ├── main.py
    └── static/
        └── index.html
```

## Installation

```bash
pip install -r requirements.txt
```

## Run the project

From inside the `src` folder:

```bash
python main.py crawl --num-docs 10
python main.py build
python main.py serve
```

Open `http://127.0.0.1:8000` to use the search interface.

## CLI examples

```bash
python main.py search "how do attackers steal passwords" --mode keyword --top-k 5
python main.py search "protect a login with another code" --mode semantic --top-k 5
python main.py boolean "malware AND phishing"
python main.py evaluate
```

Semantic search requires internet access the first time to download the model. Keyword search, the local API, and the interface work locally after the documents and dependencies are available.
