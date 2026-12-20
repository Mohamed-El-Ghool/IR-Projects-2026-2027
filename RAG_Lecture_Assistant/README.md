
# RAG Lecture Assistant

A Python-based Retrieval-Augmented Generation (RAG) system
designed to answer questions using Information Retrieval lectures
and section materials.

## Project Overview

The system combines semantic search and keyword search
to retrieve relevant lecture chunks and generate answers
using a language model.

## Main Features

- PDF text extraction
- Text preprocessing and chunking
- Semantic search using BAAI/bge-m3
- Keyword search using BM25
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- Top-K document ranking
- Answer generation using Google FLAN-T5 Base
- Source and page reference display
- Arabic web interface for asking questions and viewing sources

## Technologies

- Python
- Sentence Transformers
- ChromaDB
- BM25
- Hugging Face Transformers
- FLAN-T5 Large

## Project Structure

- src/: Python source code
- requirements.txt: Required dependencies
- README.md: Project documentation

## Installation

Clone the repository:

```bash
git clone https://github.com/USERNAME/RAG_Lecture_Assistant.git
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Add the lecture PDF files locally and run the document
processing and indexing scripts before starting the assistant.

## Run

On Windows, double-click `run_app.bat` to open the web interface in your browser.
The launcher reuses an already-running server or waits for a new one to become
ready before opening the page. Closing the browser does not stop the server;
run the launcher again to reopen the interface. After restarting Windows,
double-click the launcher to start the server again.
To start it automatically when you sign in to Windows, place a shortcut to
`run_app.bat` in your Windows Startup folder (open it with `Win+R`, then enter
`shell:startup`).
Alternatively, run:

```bash
python -m streamlit run src/app.py
```

The first search loads the embedding and answer-generation models; the first
model download may take a while. The console version is still available with:

```bash
python src/rag_assistant.py
```

## Notes

Original lecture PDFs, virtual environments, and redundant generated artifacts
are not included in this repository. The app requires `src/chunks.json` and
`src/chroma_db/`; keep the GitHub repository private because the chunks contain
extracted lecture text.

The embedding and generation models are downloaded
when required.

## Project Status

Implemented:
- Document processing
- Semantic retrieval
- BM25 keyword retrieval
- Hybrid retrieval and ranking
- Answer generation
