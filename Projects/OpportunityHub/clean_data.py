import json
import re
import sys
import unicodedata
from pathlib import Path

# Import cleaning function
sys.path.insert(
    0,
    str(Path(__file__).parent / "src" / "crawler")
)

from common import clean_html


INPUT_FILE = Path("data/opportunities.json")
OUTPUT_FILE = Path("data/opportunities_cleaned.json")


def clean_text(value):
    """Clean text while preserving its meaning."""

    if not isinstance(value, str):
        return value

    # Unicode normalization
    value = unicodedata.normalize("NFC", value)

    # Remove HTML tags and decode HTML entities
    value = clean_html(value)

    # Remove unnecessary control characters
    value = "".join(
        char for char in value
        if unicodedata.category(char) != "Cc"
        or char in "\n\t"
    )

    # Normalize spaces
    value = re.sub(r"\s+", " ", value).strip()

    return value


def clean_tags(tags):

    if isinstance(tags, list):
        return [
            clean_text(tag)
            for tag in tags
            if isinstance(tag, str) and clean_text(tag)
        ]

    if isinstance(tags, str):
        return clean_text(tags)

    return []


def main():

    print("=" * 55)
    print("OPPORTUNITYHUB - TEXT CLEANING")
    print("=" * 55)

    if not INPUT_FILE.exists():
        print("Error: Dataset not found!")
        return

    # Load original dataset
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    original_count = len(data)

    print(f"Original records: {original_count}")

    text_columns = [
        "title",
        "organization",
        "country",
        "level",
        "field",
        "language",
        "description"
    ]

    modified_values = 0

    # Clean records
    for record in data:

        for column in text_columns:

            if column in record:

                old_value = record[column]
                new_value = clean_text(old_value)

                if old_value != new_value:
                    modified_values += 1

                record[column] = new_value

        if "tags" in record:
            record["tags"] = clean_tags(record["tags"])

    # Save cleaned data separately
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )

    # Verification
    unique_ids = len({
        record["id"] for record in data
    })

    print("\nCLEANING RESULTS")
    print("-" * 55)
    print(f"Original records: {original_count}")
    print(f"Cleaned records: {len(data)}")
    print(f"Modified text values: {modified_values}")
    print(f"Unique IDs: {unique_ids}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nText Cleaning Completed Successfully!")


if __name__ == "__main__":
    main()