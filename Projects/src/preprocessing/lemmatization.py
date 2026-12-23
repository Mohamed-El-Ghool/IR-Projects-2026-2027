import json
import re
import unicodedata
from pathlib import Path
from collections import Counter

from nltk import pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "opportunities_no_stopwords.json"
OUTPUT_FILE = BASE_DIR / "data" / "opportunities_lemmatized.json"


# ==========================================
# INITIALIZE LEMMATIZER
# ==========================================

lemmatizer = WordNetLemmatizer()


# ==========================================
# TOKEN CLEANING
# ==========================================

def clean_token(token):

    if not isinstance(token, str):
        return ""

    token = token.strip()

    while token and unicodedata.category(token[0])[0] in ("P", "S"):
        token = token[1:]

    while token and unicodedata.category(token[-1])[0] in ("P", "S"):
        token = token[:-1]

    return token


# ==========================================
# POS CONVERSION
# ==========================================

def get_wordnet_pos(tag):

    if tag.startswith("J"):
        return wordnet.ADJ

    elif tag.startswith("V"):
        return wordnet.VERB

    elif tag.startswith("N"):
        return wordnet.NOUN

    elif tag.startswith("R"):
        return wordnet.ADV

    return wordnet.NOUN


# ==========================================
# LEMMATIZATION
# ==========================================

def apply_lemmatization(tokens):

    if not isinstance(tokens, list):
        return []

    cleaned_tokens = []
    english_positions = []
    english_words = []

    for index, token in enumerate(tokens):

        token = clean_token(token)

        if not token:
            continue

        if token.isascii() and token.isalpha():

            english_positions.append(len(cleaned_tokens))
            english_words.append(token.lower())
            cleaned_tokens.append(token.lower())

        else:

            cleaned_tokens.append(token)

    # POS tagging improves lemmatization. If an NLTK tagger corpus is not
    # installed, safely fall back to noun lemmatization instead of crashing.
    try:
        tagged_words = pos_tag(english_words)
    except LookupError:
        tagged_words = [(word, "NN") for word in english_words]

    for position, (word, tag) in zip(english_positions, tagged_words):
        try:
            lemma = lemmatizer.lemmatize(word, pos=get_wordnet_pos(tag))
        except LookupError:
            # WordNet data is optional at runtime; preserve the normalized token.
            lemma = word
        cleaned_tokens[position] = lemma

    return cleaned_tokens


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("OPPORTUNITYHUB - LEMMATIZATION")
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

    original_total = 0
    lemmatized_total = 0

    token_counter = Counter()

    # ======================================
    # PROCESS DOCUMENTS
    # ======================================

    for record in data:

        for field in token_fields:

            tokens = record.get(field, [])

            if not isinstance(tokens, list):
                tokens = []

            original_total += len(tokens)

            lemmatized = apply_lemmatization(tokens)

            output_field = field.replace(
                "_filtered_tokens",
                "_lemmas"
            )

            record[output_field] = lemmatized

            lemmatized_total += len(lemmatized)
            token_counter.update(lemmatized)

    # ======================================
    # SAVE OUTPUT
    # ======================================

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

    # ======================================
    # RESULTS
    # ======================================

    print("\nLEMMATIZATION RESULTS")
    print("-" * 60)

    print(f"Total documents: {len(data)}")
    print(f"Original tokens: {original_total}")
    print(f"Lemmatized tokens: {lemmatized_total}")
    print(f"Unique lemmas: {len(token_counter)}")

    print("\nMost common lemmas:")

    for lemma, frequency in token_counter.most_common(15):
        print(f"{lemma}: {frequency}")

    # ======================================
    # SAMPLE
    # ======================================

    if data:

        sample = data[0]

        print("\nSAMPLE COMPARISON")
        print("-" * 60)

        print("Original title:", sample.get("title", ""))

        print(
            "Before:",
            sample.get("title_filtered_tokens", [])
        )

        print(
            "After:",
            sample.get("title_lemmas", [])
        )

    # Validation
    if original_total == lemmatized_total:
        print("\nToken count validation: PASSED")
    else:
        print("\nToken count validation: FAILED")

    print("\nOutput:", OUTPUT_FILE)
    print("\nLemmatization completed successfully!")


if __name__ == "__main__":
    main()