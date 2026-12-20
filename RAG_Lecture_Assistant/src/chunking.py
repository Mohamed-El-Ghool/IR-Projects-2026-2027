
import json
from pathlib import Path

# Get the project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "src"

# Read processed JSON
input_file = DATA_DIR / "extracted_pages.json"

with open(input_file, "r", encoding="utf-8") as file:
    pages = json.load(file)


def create_chunks(pages, chunk_size=500, overlap=50):

    chunks = []

    for page in pages:

        words = page["text"].split()
        start = 0

        while start < len(words):

            end = start + chunk_size
            chunk_text = " ".join(words[start:end])

            chunks.append({
                "source": page["source"],
                "page": page["page"],
                "text": chunk_text
            })

            start += chunk_size - overlap

    return chunks


# Create chunks
chunks = create_chunks(pages)

# Save chunks
output_file = DATA_DIR / "chunks.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=4)

print("Total pages:", len(pages))
print("Total chunks:", len(chunks))
print("First chunk:")
print(chunks[0])
print("Chunks saved successfully!")





# Check chunking results

empty_pages = [
    page for page in pages
    if not page["text"].strip()
]

chunk_sizes = [
    len(chunk["text"].split())
    for chunk in chunks
]

print("\n--- Chunking Quality Check ---")
print("Empty pages:", len(empty_pages))
print("Chunks with no text:", sum(
    1 for chunk in chunks if not chunk["text"].strip()
))
print("Smallest chunk:", min(chunk_sizes) if chunk_sizes else 0, "words")
print("Largest chunk:", max(chunk_sizes) if chunk_sizes else 0, "words")

