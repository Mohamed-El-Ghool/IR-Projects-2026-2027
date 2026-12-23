"""Unicode-aware tokenization for English and Arabic opportunity records."""
import json
import re
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict

BASE_DIR = Path(__file__).resolve().parents[2]
INPUT_FILE = BASE_DIR / "data" / "opportunities_cleaned.json"
OUTPUT_FILE = BASE_DIR / "data" / "opportunities_tokenized.json"

# Keep internal +, # and . when they are part of common technical terms (C++, C#, .NET).
TOKEN_RE = re.compile(r"(?u)(?:\.net|c\+\+|c\#|[\w]+(?:[.+#-][\w+#]+)*)")
ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")

def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text or "")).replace("ـ", "")
    text = ARABIC_DIACRITICS.sub("", text)
    # Normalize common Arabic letter variants without changing meaning-bearing words.
    return text.translate(str.maketrans({"أ":"ا", "إ":"ا", "آ":"ا", "ى":"ي"})).casefold()

def tokenize_text(text):
    if not isinstance(text, str) or not text.strip():
        return []
    return [t for t in TOKEN_RE.findall(normalize_text(text)) if any(ch.isalnum() or unicodedata.category(ch).startswith("L") for ch in t)]

def tokenize_record(record):
    for field in ("title", "description", "organization", "requirements"):
        record[f"{field}_tokens"] = tokenize_text(record.get(field, ""))
    tags = record.get("tags", [])
    if isinstance(tags, list):
        record["tags_tokens"] = [t for tag in tags if isinstance(tag, str) for t in tokenize_text(tag)]
    else:
        record["tags_tokens"] = tokenize_text(tags)
    return record

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    counts, fields = Counter(), defaultdict(int)
    token_fields = ["title_tokens", "description_tokens", "organization_tokens", "requirements_tokens", "tags_tokens"]
    for record in data:
        tokenize_record(record)
        for field in token_fields:
            counts.update(record[field]); fields[field] += len(record[field])
    OUTPUT_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TOKENIZATION complete | documents={len(data):,} | tokens={sum(counts.values()):,} | vocabulary={len(counts):,}")
    for field, count in fields.items(): print(f"{field}: {count:,}")
    print(f"Output: {OUTPUT_FILE}")

if __name__ == "__main__": main()
