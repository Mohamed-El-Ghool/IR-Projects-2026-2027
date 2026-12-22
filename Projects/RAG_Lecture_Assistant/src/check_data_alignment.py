
import json
import chromadb

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

FILES = {
    "main": BASE_DIR / "chunks.json",
    "processed": BASE_DIR / "processed" / "chunks.json",
    "metadata": BASE_DIR / "embeddings_output" / "chunks_metadata.json"
}

DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "lecture_chunks"


def load_json(path):

    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compare_chunks(name1, data1, name2, data2):

    if data1 is None or data2 is None:
        return

    print(f"\nComparing {name1} vs {name2}")

    print("Counts:", len(data1), len(data2))

    if len(data1) != len(data2):
        print("COUNT MISMATCH!")
        return

    mismatches = []

    for i, (a, b) in enumerate(zip(data1, data2)):

        if (
            a.get("source") != b.get("source")
            or str(a.get("page")) != str(b.get("page"))
            or a.get("text", "").strip() != b.get("text", "").strip()
        ):
            mismatches.append(i)

    print("Mismatched chunks:", len(mismatches))

    if mismatches:
        print("First mismatched indexes:", mismatches[:10])
    else:
        print("Perfect match!")


def main():

    print("=" * 60)
    print("DATA ALIGNMENT CHECK")
    print("=" * 60)

    data = {}

    for name, path in FILES.items():

        data[name] = load_json(path)

        print(f"\n{name}:")
        print("Path:", path)
        print("Exists:", path.exists())

        if data[name] is not None:
            print("Chunks:", len(data[name]))

    compare_chunks(
        "main",
        data["main"],
        "processed",
        data["processed"]
    )

    compare_chunks(
        "main",
        data["main"],
        "metadata",
        data["metadata"]
    )

    compare_chunks(
        "processed",
        data["processed"],
        "metadata",
        data["metadata"]
    )

    print("\n" + "=" * 60)
    print("CHECKING CHROMADB")
    print("=" * 60)

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    db_data = collection.get(
        include=["documents", "metadatas"]
    )

    print("ChromaDB count:", collection.count())

    db_records = {
        chunk_id: {
            "text": text,
            "source": metadata["source"],
            "page": str(metadata["page"])
        }
        for chunk_id, text, metadata in zip(
            db_data["ids"],
            db_data["documents"],
            db_data["metadatas"]
        )
    }

    print("Retrieved DB records:", len(db_records))

    if data["metadata"] is not None:

        mismatches = []

        for i, chunk in enumerate(data["metadata"]):

            chunk_id = f"chunk_{i:04d}"

            db_chunk = db_records.get(chunk_id)

            if db_chunk is None:
                mismatches.append(chunk_id)
                continue

            if (
                chunk["text"].strip() != db_chunk["text"].strip()
                or chunk["source"] != db_chunk["source"]
                or str(chunk["page"]) != db_chunk["page"]
            ):
                mismatches.append(chunk_id)

        print("ChromaDB mismatches:", len(mismatches))

        if mismatches:
            print("First mismatches:", mismatches[:10])
        else:
            print("ChromaDB matches metadata perfectly!")

    print("\n" + "=" * 60)
    print("ALIGNMENT CHECK COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
