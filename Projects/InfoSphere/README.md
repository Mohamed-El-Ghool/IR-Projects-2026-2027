# Academic Document Search Engine

**Team:** InfoSphere

## Student Name(s)

1. وسيم اشرف نادي اسحق
2. أبانوب سامي دقش حنا
3. مايكل مجدي سعيد اسعد
4. احمد شعبان عرابي مهني
5. ابانوب نبيل دانيال عبدالسيد
6. ابرام ماجد عبد السيد
7. ابرام اشرف مكرم ابراهيم
8. احمد عبد اللطيف عثمان

## Project Description

A search engine for academic documents. The collection is 120 pages from the scikit-learn documentation (user guide and API reference), collected with a web crawler. The user types a query and gets the most relevant pages with a rank, score, title, URL and snippet. The project has two search methods, keyword search and semantic search, and compares them.

How it works:

1. **Web crawling:** `requests` and `BeautifulSoup` start from one page, follow its links and save 120 pages (title, URL, text) to `documents.json`.
2. **Text preprocessing:** tokenization, stop words removal and lemmatization with spaCy. The same function is used for documents and queries.
3. **Document representation:** every document and the query become a TF-IDF vector. The page title is a separate field with extra weight.
4. **Inverted index:** each term maps to the documents that contain it and its term frequency, `term -> {doc_id: tf}`.
5. **TF-IDF:** weight = `(1 + log tf) * log(N / df)`.
6. **Keyword search:** cosine similarity between the query vector and every document vector, ranked from highest to lowest.
7. **Semantic search:** the pages are split into chunks, converted to embeddings with Sentence Transformers (`all-MiniLM-L6-v2`) and searched by meaning.
8. **Vector database:** the chunk embeddings are stored and searched with ChromaDB.
9. **Evaluation:** Precision, Recall, F1, MAP, MRR and NDCG for keyword and semantic search on 16 test queries, plus recall@k of ChromaDB against exact search.

## Evaluation Results

Measured on 16 test queries. The relevant pages for each query were chosen by the team from the page titles.

| Metric | Keyword search | Semantic search |
|---|---|---|
| Precision@5 | 0.388 | 0.388 |
| Recall@5 | 0.756 | 0.753 |
| F1@5 | 0.461 | 0.457 |
| MAP | 0.724 | 0.678 |
| MRR | 0.796 | 0.792 |
| NDCG@5 | 0.723 | 0.695 |

Mean recall@5 of the ChromaDB index against exact search: 1.000.

## Technologies and Tools Used

- Python
- Jupyter Notebook
- requests, BeautifulSoup, validators (crawling)
- spaCy (tokenization, stop words, lemmatization)
- NumPy (vectors and cosine similarity)
- sentence-transformers (embeddings)
- ChromaDB (vector database)
- Flask, HTML, CSS (web interface)

## How to Run the Project

1. Install the requirements and the spaCy model:

   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

2. **Notebook:** open `src/Academic_Search_Engine.ipynb` and run the cells from top to bottom. `documents.json` is included, so the crawling cell can be skipped. The first run of the semantic search section downloads the embedding model (about 90 MB) and creates a `chroma_db` folder.

3. **Web interface:**

   ```bash
   cd src
   python app.py
   ```

   Then open http://127.0.0.1:5000 in the browser. Use the search-method selector to switch between **Keyword Search** (TF-IDF and cosine similarity) and **Semantic Search** (Sentence Transformers and ChromaDB).

   The first Keyword Search request takes a minute because the documents are preprocessed once and saved to `docs_terms.json`. The first Semantic Search request downloads the embedding model and builds a persistent ChromaDB collection (`chroma_db`) from the included documents, which can take several minutes. Later searches reuse the saved data.

## Project Structure

```text
requirements.txt
README.md
screenshots/
├── keyword.png
├── semantic.png
└── comparison.png
src/
├── Academic_Search_Engine.ipynb
├── documents.json
├── app.py
├── search_engine.py
├── templates/
│   └── index.html
└── static/
    └── style.css
    └── Logo.png
    └── favicon.ico            
```

## Screenshots or Demonstration

### Keyword search

![Keyword search](screenshots/keyword.png)

### Semantic search

![Semantic search](screenshots/semantic.png)

### Semantic search and keyword search

![Semantic and keyword search side by side](screenshots/comparison.png)
