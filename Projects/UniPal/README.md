# UniPal 🎓

UniPal is a small **search engine for lecture notes and web pages**, built with Python and Streamlit
for an Information Retrieval course. You give it PDF lectures (or let it crawl the web), and then you
can search them, compare ranking methods, and measure how good the results are.

## What it can do

| Topic | Where you see it in UniPal |
|---|---|
| **Web crawling** | Sidebar → *Web crawler*. Starts from information-retrieval pages (Stanford IR book, Wikipedia), follows links politely, cleans the HTML with BeautifulSoup, and indexes the pages. |
| **Text preprocessing** | Tokenization, stop-word removal, **stemming** (Porter, Snowball, Lancaster) and **lemmatization** (NLTK, spaCy). Pick one in *Text processing & semantic model*, or compare them in the *Text preprocessing lab*. |
| **Document representation** | *Term-Document Matrix* panel: rows are terms, columns are documents, values are counts or TF-IDF weights. |
| **Inverted index** | Built when the app starts. The same panel has a lookup box: type a term and see which documents contain it. |
| **TF-IDF** | Documents and queries are turned into TF-IDF vectors. |
| **Cosine similarity** | Documents are ranked by cosine similarity to the query (method *Vector Space Cosine*). |
| **Semantic search** | Sentence Transformers turn text into embeddings, so a query can match a page that uses different words. |
| **Vector database** | Embeddings are stored in a **ChromaDB** collection (folder `unipal_chroma`) and searched there. |
| **Evaluation** | Precision, Recall, F1, NDCG, Average Precision and Reciprocal Rank for one query. Add several queries to a test set to get **MAP** and **MRR**. |

Extras: exact phrase search, related-term suggestions (WordNet), Hybrid ranking (Reciprocal Rank Fusion),
SimHash near-duplicate removal, category filter, highlighted matches, saved pages, and CSV export.

## Requirements

- Python **3.10 or newer** (3.10 to 3.12 recommended)
- An internet connection the first time (downloads NLTK data, the spaCy model, the embedding model and, if you crawl, the web pages)
- The packages in `requirements.txt`

## Install

Open a terminal in the project folder, then run:

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

(`en_core_web_sm` is downloaded automatically if you skip the second line, but doing it now avoids a wait later.)

## Run

```bash
python -m streamlit run "project(IR).py"
```

The browser opens at <http://localhost:8501>. Press **Ctrl + C** in the terminal to stop it.

The first start is slow because the embedding model is downloaded. After that it starts fast.

## How to use it

1. **Add your lectures:** put your `.pdf` files in the same folder as `project(IR).py`, then start the app.
   With no PDFs, UniPal uses 4 small sample documents.
2. **Crawl the web (optional):** open *Web crawler* in the sidebar and click **Start crawling**.
   The defaults crawl up to 20 pages starting from the Stanford *Introduction to Information Retrieval* book
   and the Wikipedia article on Information Retrieval. The pages are saved in `crawled_pages.json`
   and added to the index. **Clear crawled pages** removes them again.
3. **Search:** type a query, choose a retrieval method, and read the highlighted results.
   Tick *Compare all retrieval methods* to see them side by side.
4. **Explore:** open the *preprocessing lab*, the *Term-Document Matrix* panel, and *Evaluate retrieval quality*.

### Retrieval methods

- **Lexical Search (TF-IDF):** sums TF-IDF weights of the query words found in each document.
- **Vector Space Cosine (TF-IDF):** cosine similarity between TF-IDF vectors.
- **Semantic Search:** cosine similarity between sentence embeddings stored in ChromaDB.
  Long pages are split into chunks, and a page is scored by its best chunk.
  For Arabic text choose the *multilingual* model in the settings.
- **Hybrid RRF Fusion:** combines the rankings above into one list.

### About the crawler

- It follows `robots.txt` and waits at least the chosen delay between two requests to the same site.
- It keeps one queue per website and takes turns between them, so every seed gets pages.
- With *Focused crawling* on, links whose text or address mention information-retrieval words are visited first.
- Please crawl only sites you are allowed to crawl, and keep the page limit small.

## Project files

| File | Purpose |
|---|---|
| `project(IR).py` | The whole application |
| `requirements.txt` | Python packages |
| `crawled_pages.json` | Created after a crawl (saved pages) |
| `unipal_chroma/` | Created automatically (ChromaDB vector store). Safe to delete. |

## Troubleshooting

- **`streamlit` is not recognized:** use `python -m streamlit run ...` as shown above (or `py -m ...` on Windows).
- **Semantic search is off:** the embedding model could not be downloaded or the packages are missing.
  Check your internet connection and click *Retry semantic setup* in the sidebar settings. The other methods keep working.
- **New PDFs do not appear:** stop the app (Ctrl + C) and start it again.
- **A crawl returns 0 pages:** check the seed URLs and your connection. Some sites block crawlers in `robots.txt`.

## Built with

Python · Streamlit · NLTK · spaCy · scikit-learn · Sentence Transformers · ChromaDB · BeautifulSoup · requests · pypdf
