# OpportunityHub
### Intelligent Job, Internship & Opportunity Discovery System

## 1. Project Overview

OpportunityHub is an Information Retrieval project designed to help users discover relevant jobs, internships, and other professional opportunities.

The project provides a search system that processes opportunity data and retrieves relevant results using traditional Information Retrieval techniques and an initial multilingual semantic-search implementation.

The package includes an original dataset of **6,222 opportunity records**, existing indexing artifacts, and the latest improvements to preprocessing, cosine similarity, query-intent detection, and hybrid search.

The main goal is to improve search relevance, support technical queries, and provide a foundation for multilingual opportunity discovery.

## 2. Team Members

| No. | Student Name |
|---|---|
| 1 | امنه احمد محمد سمير راضي  |
| 2 | جهاد هشام خلف محمد     |
| 3 | ساره ابراهيم عطيه محمود   |
| 4 | شهد عبدالرحيم فراج خليفه   |
| 5 | شهد احمد محمد محمد |


## 3. Dataset

- Total Records: 6,222 opportunities.
- Data Types: Jobs, internships, and other opportunities.
- Original source dataset: Preserved under `data/backup/`.
- Existing indexing and TF-IDF artifacts are included.

## 4. Main Features

### Information Retrieval
- TF-IDF-based document representation.
- Cosine similarity for document ranking.
- Existing indexing artifacts.
- Lexical and hybrid search.

### Text Preprocessing
- Unicode normalization.
- Arabic text normalization.
- Tokenization.
- Stopword removal.
- Stemming.
- Lemmatization.
- Technical token preservation.
- Negation-aware stopword removal.

### Query Processing
- Query-intent detection.
- Limited typo correction.
- Field-aware ranking.
- Sparse cosine similarity.

### Multilingual Semantic Search
- Initial multilingual embedding implementation.
- Arabic and English semantic representation.
- Sentence Transformers integration.
- Optional semantic vector generation.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| Pandas | Data processing |
| TF-IDF | Text representation |
| Cosine Similarity | Similarity calculation |
| NLP | Text preprocessing |
| Sentence Transformers | Multilingual embeddings |
| ChromaDB | Not included in the current package scope |
| PowerShell | Windows environment setup |

## 6. Project Structure

```text
OpportunityHub/
│
├── app.py
├── audit_data.py
├── clean_data.py
├── requirements.txt
├── requirements-semantic.txt
│
├── data/
│   ├── backup/
│   ├── evaluation/
│   ├── index/
│   └── semantic/
│
└── src/
    ├── crawler/
    ├── evaluation/
    ├── indexing/
    ├── preprocessing/
    ├── retrieval/
    └── semantic/
```

## 7. Installation and Setup

### Requirements
- Windows
- Python 3.11
- PowerShell

### Step 1: Create a Virtual Environment

```powershell
py -3.11 -m venv .venv
```

### Step 2: Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Step 3: Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### Step 4: Install Dependencies

```powershell
pip install -r requirements.txt
```

## 8. Running the Search Engine

Run the lexical/hybrid search engine:

```powershell
python src/retrieval/search.py
```

### Example Queries

Try the following queries separately:

- `python developer remote`
- `paython devolper remoot`
- `remote data analyst`
- `machine learning intern`

The search engine uses the included TF-IDF and indexing artifacts. Rebuilding the index is not necessary for ordinary searches.

## 9. Preprocessing and Index Rebuilding

Run these commands only when the original source data has changed.

Execute from the project root in the following order:

```powershell
python clean_data.py
python src/preprocessing/tokenization.py
python src/preprocessing/stopwords_removal.py
python src/preprocessing/stemming.py
python src/preprocessing/lemmatization.py
python src/indexing/build_index.py
python src/retrieval/tfidf.py
```

**Important:** Rebuilding may take time and replaces derived artifacts. The original source dataset is preserved under `data/backup/`.

## 10. Cosine Similarity

Cosine similarity is implemented in:

```text
src/retrieval/cosine_similarity.py
```

It is used by the hybrid search engine.

To run its lightweight self-test:

```powershell
python src/retrieval/cosine_similarity.py
```

## 11. Optional Multilingual Semantic Search

The initial Sentence Transformers implementation is available in:

```text
src/semantic/semantic_search.py
```

It generates multilingual embeddings using:

`paraphrase-multilingual-MiniLM-L12-v2`

The model represents opportunity information using:
- Titles
- Organizations
- Tags
- Descriptions

### Installation

```powershell
pip install -r requirements-semantic.txt
```

### Generate Semantic Embeddings

```powershell
python src/semantic/semantic_search.py
```

The first execution downloads the multilingual model and processes the 6,222 opportunity records.

Generated files are stored under:

```text
data/semantic/
```

Semantic embedding generation is optional and is not required for ordinary TF-IDF search.

## 12. Current Scope and Limitations

- The dataset contains 6,222 opportunity records.
- Existing indexing and TF-IDF artifacts are included.
- Text preprocessing supports Unicode normalization, Arabic normalization, technical tokens, and negation-aware stopword removal.
- Search includes query-intent detection, limited typo correction, field-aware ranking, and sparse cosine similarity.
- Semantic embeddings are implemented as an initial standalone module and must be generated locally.
- ChromaDB integration, formal relevance judgments and IR metrics, and the user interface are not included in this package yet.
- The raw dataset does not contain populated requirements fields.
- Some source tags may be noisy.
- The system does not invent missing requirements.

## 13. Additional Documentation

For further technical details and development notes, see:

- `README_IMPROVEMENTS_AR.md`
- `README_MODIFICATIONS.txt`

## 14. Future Improvements

Potential future development includes:

- Expanding multilingual semantic retrieval.
- Improving query translation and typo correction.
- Integrating semantic and lexical ranking.
- Developing formal relevance judgments and IR evaluation.
- Improving data quality and source coverage.
- Developing a complete user interface.

---

**OpportunityHub – Discover Opportunities, Search Smarter.**