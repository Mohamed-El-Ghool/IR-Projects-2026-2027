import json
from pathlib import Path
from collections import Counter

from nltk.corpus import stopwords
import re
import unicodedata

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "opportunities_tokenized.json"
OUTPUT_FILE = BASE_DIR / "data" / "opportunities_no_stopwords.json"


# Fallback Arabic stopwords
ARABIC_FALLBACK = {
    "في", "من", "على", "إلى", "عن", "أن", "إن",
    "كان", "كانت", "هو", "هي", "هذا", "هذه",
    "ذلك", "تلك", "ما", "لا", "لم", "لن",
    "مع", "بين", "كل", "بعد", "قبل", "أو",
    "ثم", "حتى", "كما", "قد", "هناك", "التي",
    "الذي", "الذين", "التي", "أي", "أنت",
    "أنا", "نحن", "هم", "هن", "بها", "به",
    "لها", "له", "عند", "عندما"
}


def load_stopwords():

    # English stopwords
    try:
        english_words = set(stopwords.words("english"))
    except LookupError:
        raise RuntimeError(
            "NLTK English stopwords not found. "
            "Run: python -c \"import nltk; nltk.download('stopwords')\""
        )

    # Arabic stopwords
    try:
        arabic_words = set(stopwords.words("arabic"))
    except (OSError, LookupError):
        arabic_words = set()

    arabic_words.update(ARABIC_FALLBACK)
    # Negation changes meaning (e.g. "no experience" / "not required"), so retain it.
    english_words.difference_update({"no", "nor", "not", "n't"})
    arabic_words.difference_update({"لا", "لم", "لن", "ليس", "ليست", "غير"})

    return english_words, arabic_words


def normalize_for_stopword(token):
    token = unicodedata.normalize("NFKC", token).replace("ـ", "")
    token = re.sub(r"[\u064B-\u065F\u0670]", "", token)
    return token.translate(str.maketrans({"أ":"ا", "إ":"ا", "آ":"ا", "ى":"ي"})).casefold()


def remove_stopwords(tokens, english_words, arabic_words):

    if not isinstance(tokens, list):
        return []

    cleaned_tokens = []

    for token in tokens:

        if not isinstance(token, str):
            continue

        normalized_token = normalize_for_stopword(token)

        if normalized_token in english_words:
            continue

        if normalized_token in arabic_words:
            continue

        cleaned_tokens.append(token)

    return cleaned_tokens


def main():

    print("=" * 60)
    print("OPPORTUNITYHUB - STOP WORDS REMOVAL")
    print("=" * 60)

    if not INPUT_FILE.exists():
        print("Error: Tokenized dataset not found!")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    english_words, arabic_words = load_stopwords()

    token_fields = [
        "title_tokens",
        "description_tokens",
        "organization_tokens",
        "requirements_tokens",
        "tags_tokens"
    ]

    original_count = 0
    cleaned_count = 0

    original_counter = Counter()
    cleaned_counter = Counter()

    for record in data:

        for field in token_fields:

            tokens = record.get(field, [])

            if not isinstance(tokens, list):
                tokens = []

            original_count += len(tokens)
            original_counter.update(tokens)

            cleaned_tokens = remove_stopwords(
                tokens,
                english_words,
                arabic_words
            )

            record[field.replace("_tokens", "_filtered_tokens")] = (
                cleaned_tokens
            )

            cleaned_count += len(cleaned_tokens)
            cleaned_counter.update(cleaned_tokens)

    # Save result
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

    removed_count = original_count - cleaned_count

    print("\nSTOP WORDS REMOVAL RESULTS")
    print("-" * 60)

    print(f"Total documents: {len(data)}")
    print(f"Original tokens: {original_count}")
    print(f"Remaining tokens: {cleaned_count}")
    print(f"Removed stop words: {removed_count}")

    print(f"\nEnglish stopwords: {len(english_words)}")
    print(f"Arabic stopwords: {len(arabic_words)}")

    print("\nMost common remaining tokens:")

    for token, frequency in cleaned_counter.most_common(15):
        print(f"{token}: {frequency}")

    # Sample
    if data:

        sample = data[0]

        print("\nSAMPLE")
        print("-" * 60)

        print("Title:", sample.get("title", ""))

        print(
            "Before:",
            sample.get("description_tokens", [])[:20]
        )

        print(
            "After:",
            sample.get("description_filtered_tokens", [])[:20]
        )

    print("\nOutput:", OUTPUT_FILE)
    print("\nStop Words Removal completed successfully!")


if __name__ == "__main__":
    main()