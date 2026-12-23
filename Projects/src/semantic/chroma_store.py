"""
OpportunityHub - ChromaDB Vector Database

Responsible for:
1. Loading opportunity documents
2. Generating multilingual embeddings
3. Storing embeddings in ChromaDB
4. Searching stored vectors
"""

import json
import sys

from pathlib import Path

import chromadb

from semantic_search import SemanticSearch
from query_translator import translate_query


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT
    / "data"
    / "opportunities_lemmatized.json"
)

CHROMA_DIR = (
    ROOT
    / "data"
    / "chroma_db"
)

COLLECTION_NAME = "opportunityhub"


# ============================================================
# LOAD DOCUMENTS
# ============================================================

def load_documents():

    with DATA_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# CHROMA CLIENT
# ============================================================

def get_client():

    return chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )


# ============================================================
# BUILD DATABASE
# ============================================================

def build_database():

    print("\nLoading opportunities...")

    documents = load_documents()

    print(
        "Documents loaded:",
        len(documents)
    )

    semantic = SemanticSearch()

    client = get_client()

    # Delete old collection

    try:

        client.delete_collection(
            COLLECTION_NAME
        )

    except Exception:
        pass

    collection = client.create_collection(

        name=COLLECTION_NAME,

        metadata={
            "hnsw:space": "cosine"
        }

    )

    batch_size = 100

    for start in range(
        0,
        len(documents),
        batch_size
    ):

        batch = documents[
            start:start + batch_size
        ]

        ids = []

        texts = []

        metadatas = []

        for index, doc in enumerate(
            batch,
            start=start
        ):

            document_id = str(
                doc.get("id", index)
            )

            title = str(
                doc.get("title", "")
            )

            description = str(
                doc.get("description", "")
            )

            text = (
                title + " " + description
            ).strip()

            if not text:
                continue

            ids.append(document_id)

            texts.append(text)

            metadatas.append({

                "title": title[:500],

                "type": str(
                    doc.get("type", "unknown")
                ),

                "remote": str(
                    doc.get("remote", False)
                ),

                "level": str(
                    doc.get("level", "unknown")
                ),

                "country": str(
                    doc.get("country", "unknown")
                )

            })

        if not ids:
            continue

        embeddings = semantic.model.encode(

            texts,

            batch_size=32,

            normalize_embeddings=True,

            show_progress_bar=False

        ).tolist()

        collection.add(

            ids=ids,

            documents=texts,

            embeddings=embeddings,

            metadatas=metadatas

        )

        print(
            f"Indexed "
            f"{min(start + batch_size, len(documents))}"
            f"/{len(documents)}"
        )

    print("\nChromaDB built successfully.")

    print(
        "Stored documents:",
        collection.count()
    )


# ============================================================
# SEMANTIC SEARCH
# ============================================================

def search_database(
    query,
    n_results=10,
    opportunity_type=None
):

    client = get_client()

    collection = client.get_collection(
        COLLECTION_NAME
    )

    if collection.count() == 0:

        print("The vector database is empty.")

        return

    semantic = SemanticSearch()

    translated_query = translate_query(
        query
    )

    query_embedding = semantic.encode_query(
        translated_query
    ).tolist()

    query_args = {

        "query_embeddings": [
            query_embedding
        ],

        "n_results": min(
            n_results,
            collection.count()
        )

    }

    if opportunity_type:

        query_args["where"] = {

            "type": opportunity_type

        }

    results = collection.query(
        **query_args
    )

    print("\nSEMANTIC SEARCH RESULTS")

    print("=" * 65)

    print("Original query:", query)

    print("Translated query:", translated_query)

    for index, document_id in enumerate(
        results["ids"][0]
    ):

        metadata = results["metadatas"][0][index]

        distance = results["distances"][0][index]

        similarity = 1 - distance

        print("\nRank:", index + 1)

        print("Document ID:", document_id)

        print("Title:", metadata["title"])

        print("Type:", metadata["type"])

        print("Remote:", metadata["remote"])

        print("Level:", metadata["level"])

        print(
            "Similarity:",
            f"{similarity:.4f}"
        )

        print("-" * 65)


# ============================================================
# COMMAND LINE
# ============================================================

def main():

    if len(sys.argv) < 2:

        print("\nCommands:")

        print(
            "python src/semantic/chroma_store.py build"
        )

        print(
            'python src/semantic/chroma_store.py search "query"'
        )

        return

    command = sys.argv[1].casefold()

    if command == "build":

        build_database()

    elif command == "search":

        if len(sys.argv) < 3:

            print("Please provide a search query.")

            return

        query = " ".join(
            sys.argv[2:]
        )

        search_database(query)

    else:

        print("Unknown command.")


if __name__ == "__main__":

    main()