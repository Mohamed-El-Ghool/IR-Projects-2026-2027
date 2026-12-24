import json
import unicodedata
from pathlib import Path
from collections import Counter

from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "opportunities_no_stopwords.json"
OUTPUT_FILE = BASE_DIR / "data" / "opportunities_stemmed.json"


# ==========================================
# INITIALIZE STEMMERS
# ==========================================

stemmers = {
    "porter": PorterStemmer(),
    "lancaster": LancasterStemmer(),
    "snowball": SnowballStemmer("english")
}


# ==========================================
# REMOVE EDGE PUNCTUATION
# ==========================================

def clean_token(token):

    if not isinstance(token, str):
        return ""

    token = token.strip()

    # Remove punctuation and symbols only from edges
    while token and unicodedata.category(token[0])[0] in ("P", "S"):
        token = token[1:]

    while token and unicodedata.category(token[-1])[0] in ("P", "S"):
        token = token[:-1]

    return token


# ==========================================
# APPLY STEMMING
# ==========================================

def apply_stemming(tokens, algorithm):

    if not isinstance(tokens, list):
        return []

    stemmer = stemmers[algorithm]
    stemmed_tokens = []

    for token in tokens:

        token = clean_token(token)

        if not token:
            continue

        # Apply English stemming only
        if token.isascii() and token.isalpha():

            stemmed = stemmer.stem(token.lower())

        else:
            # Preserve Arabic, numbers and mixed tokens
            stemmed = token

        stemmed_tokens.append(stemmed)

    return stemmed_tokens


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("OPPORTUNITYHUB - CORRECTED STEMMING")
    print("=" * 60)

    if not INPUT_FILE.exists():
        print("Error: Input file not found!")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    print(f"\nTotal documents: {len(data)}")

    token_fields = [
        "title_filtered_tokens",
        "description_filtered_tokens",
        "organization_filtered_tokens",
        "requirements_filtered_tokens",
        "tags_filtered_tokens"
    ]

    statistics = {
        algorithm: Counter()
        for algorithm in stemmers
    }

    total_counts = {
        algorithm: 0
        for algorithm in stemmers
    }

    original_total = 0

    # ======================================
    # PROCESS DOCUMENTS
    # ======================================

    for record in data:

        for field in token_fields:

            tokens = record.get(field, [])

            if not isinstance(tokens, list):
                tokens = []

            original_total += len(tokens)

            for algorithm in stemmers:

                stemmed = apply_stemming(tokens, algorithm)

                output_field = field.replace(
                    "_filtered_tokens",
                    f"_{algorithm}_stems"
                )

                record[output_field] = stemmed

                statistics[algorithm].update(stemmed)
                total_counts[algorithm] += len(stemmed)

    # ======================================
    # SAVE OUTPUT
    # ======================================

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\nSTEMMING RESULTS")
    print("-" * 60)

    print(f"Original tokens: {original_total}")

    for algorithm in stemmers:

        print(f"\n{algorithm.upper()} STEMMER")

        print(f"Total tokens: {total_counts[algorithm]}")
        print(f"Unique stems: {len(statistics[algorithm])}")

        print("Most common stems:")

        for stem, frequency in statistics[algorithm].most_common(10):
            print(f"  {stem}: {frequency}")

        if total_counts[algorithm] == original_total:
            print("Token count validation: PASSED")
        else:
            print("Token count validation: FAILED")

    # ======================================
    # SAMPLE COMPARISON
    # ======================================

    if data:

        sample = data[0]

        print("\nSAMPLE COMPARISON")
        print("-" * 60)

        print("Original title:", sample.get("title", ""))

        print(
            "Original tokens:",
            sample.get("title_filtered_tokens", [])
        )

        for algorithm in stemmers:

            field = f"title_{algorithm}_stems"

            print(
                f"{algorithm.capitalize()}:",
                sample.get(field, [])
            )

    print("\nOutput:", OUTPUT_FILE)
    print("\nStemming completed successfully!")


if __name__ == "__main__":
    main()