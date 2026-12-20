
import pymupdf
import json
from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

LECTURES_FOLDER = BASE_DIR / "pdfs"
SECTIONS_FOLDER = BASE_DIR / "data"

OUTPUT_FOLDER = BASE_DIR / "src" / "processed"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


def extract_pdf(file_path, pdf_type):

    pdf = pymupdf.open(file_path)

    pages = []

    for page_number, page in enumerate(pdf, start=1):

        text = page.get_text()

        pages.append({
            "source": file_path.name,
            "type": pdf_type,
            "page": page_number,
            "text": text
        })

    pdf.close()

    return pages


def extract_all_pdfs():

    all_pages = []

    pdf_sources = [
        (LECTURES_FOLDER, "lecture"),
        (SECTIONS_FOLDER, "section")
    ]

    for folder, pdf_type in pdf_sources:

        print(f"\nReading folder: {folder}")
        print("Folder exists:", folder.exists())

        if not folder.exists():
            print("Folder not found!")
            continue

        pdf_files = sorted(folder.glob("*.pdf"))

        print("PDF files found:", len(pdf_files))

        for pdf_file in pdf_files:

            print(f"Extracting: {pdf_file.name}")

            pages = extract_pdf(pdf_file, pdf_type)

            all_pages.extend(pages)

            print(f"Extracted {len(pages)} pages")

    output_file = OUTPUT_FOLDER / "extracted_pages.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(all_pages, file, ensure_ascii=False, indent=4)

    print("\nExtraction completed!")
    print("Total pages:", len(all_pages))
    print("Lecture pages:", sum(1 for p in all_pages if p["type"] == "lecture"))
    print("Section pages:", sum(1 for p in all_pages if p["type"] == "section"))
    print("Saved to:", output_file)


if __name__ == "__main__":
    extract_all_pdfs()
