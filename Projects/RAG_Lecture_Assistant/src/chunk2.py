
import json
from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "src" / "processed"

INPUT_FILE = DATA_DIR / "extracted_pages.json"
OUTPUT_FILE = DATA_DIR / "chunks.json"


def create_chunks(pages, chunk_size=500, overlap=50):

    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks = []

    for page in pages:

        words = page["text"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            if chunk_text.strip():

                chunks.append({
                    "source": page["source"],
                    "type": page["type"],
                    "page": page["page"],
                    "text": chunk_text
                })

            start += chunk_size - overlap

    return chunks


# Read extracted pages
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    pages = json.load(file)


# Create chunks
chunks = create_chunks(pages)


# Save chunks
with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=4)


# Quality checks
empty_pages = [
    page for page in pages
    if not page["text"].strip()
]

chunk_sizes = [
    len(chunk["text"].split())
    for chunk in chunks
]


print("\n--- Chunking Results ---")
print("Total pages:", len(pages))
print("Total chunks:", len(chunks))
print("Empty pages:", len(empty_pages))

print(
    "Lecture chunks:",
    sum(1 for chunk in chunks if chunk["type"] == "lecture")
)

print(
    "Section chunks:",
    sum(1 for chunk in chunks if chunk["type"] == "section")
)

print("Smallest chunk:", min(chunk_sizes) if chunk_sizes else 0)
print("Largest chunk:", max(chunk_sizes) if chunk_sizes else 0)

if chunks:
    print("\nFirst chunk:")
    print(chunks[0])

print("\nChunks saved to:", OUTPUT_FILE)









print("\n--- Empty Pages ---")

for page in pages:
    if not page["text"].strip():
        print(
            "Source:", page["source"],
            "| Type:", page["type"],
            "| Page:", page["page"]
        )


print("\n--- Small Chunks ---")

for chunk in chunks:
    word_count = len(chunk["text"].split())

    if word_count < 20:
        print(
            "Source:", chunk["source"],
            "| Page:", chunk["page"],
            "| Words:", word_count,
            "| Text:", chunk["text"]
        )
