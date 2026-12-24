"""Arabic-English search query translation."""

import re
from deep_translator import MyMemoryTranslator


def contains_arabic(text):
    return bool(re.search(r"[\u0600-\u06FF]", text))


def translate_query(query):

    query = query.strip()

    if not query or not contains_arabic(query):
        return query

    try:
        translated = MyMemoryTranslator(
            source="ar-SA",
            target="en-US"
        ).translate(query)

        if translated:
            print(f"Original query: {query}")
            print(f"Translated query: {translated}")
            return translated

    except Exception as error:
        print(f"Translation error: {error}")

    print("Using original query.")
    return query