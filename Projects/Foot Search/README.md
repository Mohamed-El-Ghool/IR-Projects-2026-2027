# FootSearch – Football Search Engine

## Student Name(s)

| # | Student name                                                  |
| -: | ------------------------------------------------------------- |
| 1 | أحمد خيرى أحمد محمد                           |
| 2 | ضياء الدين رضا بدوى عبدالكافى        |
| 3 | زياد وائل السيد علي عوض الله           |
| 4 | أحمد عربى فرغلى عبده حسين                |
| 5 | أحمد محمود أحمد شحاتة                       |
| 6 | محمود جاد الكريم شعبان جاد الكريم |

## Project Description

FootSearch is a small search engine for **106 football articles** (English Wikipedia pages about clubs, competitions and seasons). The user types a query, chooses a search method, and gets a ranked list of articles with a title, a link, a score and a text snippet.

The project has three search methods:

- **Exact:** finds the full phrase typed by the user.
- **Semantic:** finds text with a similar meaning, even if the words are different (sentence embeddings stored in a ChromaDB vector database).
- **Hybrid:** merges the keyword ranking (TF-IDF) and the semantic ranking with Reciprocal Rank Fusion.

What the notebook does:

1. Collects the articles with a web crawler and saves them in `documents.json` (optional).
2. Preprocesses the text: tokenization, stop words, stemming (Snowball, Porter, Lancaster) and lemmatization (NLTK, spaCy).
3. Builds a term-document matrix, an inverted index and TF-IDF vectors, and ranks with cosine similarity.
4. Compares the normalization methods and selects the best one by MAP.
5. Evaluates the search methods with Precision, Recall, F1, MAP, MRR and NDCG.
6. Shows the results in a web page served by a local Python server.

## Project Notebooks

The project includes two notebook versions:

- **FootSearch.ipynb:** Original notebook version.
- **FootSearch_v2_Edited.ipynb:** Updated notebook version.

Both notebooks are included for reference. To run the project, use the updated version:
`FootSearch_v2_Edited.ipynb`.

## Technologies and Tools Used

| Technology                                   | Used for                                            |
| -------------------------------------------- | --------------------------------------------------- |
| Python                                       | Main language                                       |
| NLTK                                         | Tokenizer, stop words, stemmers, WordNet lemmatizer |
| spaCy (`en_core_web_sm`)                   | Lemmatization                                       |
| scikit-learn                                 | Term-document matrix (`CountVectorizer`)          |
| Sentence Transformers (`all-MiniLM-L6-v2`) | Text embeddings for semantic search                 |
| ChromaDB                                     | Vector database for the embeddings                  |
| BeautifulSoup and `requests`               | Web crawling                                        |
| NumPy, pandas                                | Vectors and tables                                  |
| HTML, CSS, JavaScript                        | The search web page                                 |
| Jupyter Notebook / VS Code                   | Running the code                                    |

## How to Run the Project

1. **Put the two files in the same folder** (`src/`): `FootSearch.ipynb` and `FootSearch-3Modes.html`. Keep the exact names.
2. **Install the libraries** (a terminal in the project folder):

   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
   ```

   The first cell of the notebook does the same, so you can also skip this step.
3. Open the `src` folder in VS Code, open
   `FootSearch_v2_Edited.ipynb`, select your Python kernel,
   and click Run All.
4. When the last cell finishes, open **http://127.0.0.1:8765/** in the browser. Do not open the HTML file directly.
5. Type a query, choose Semantic, Hybrid or Exact, choose Top 5, 10 or 20, and search.

Keep the notebook open while you use the website.

**Optional – web crawler:** set `CRAWL = True` in the crawler cell to download the articles again into `documents.json`.

## Demonstration

Demo video: **[add the link to the video here]**

## Project Structure

```text
FootSearch/
├── README.md
├── requirements.txt
└── src/
    ├── FootSearch.ipynb          # all the code: crawler, search methods, evaluation, local server
    └── FootSearch-3Modes.html    # web page + data (documents, test queries, embeddings)
```
