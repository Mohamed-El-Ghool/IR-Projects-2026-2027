"""
OpportunityHub - Multilingual Hybrid Search Engine

Components:
1. TF-IDF Keyword Search
2. Semantic Search using Sentence Transformers
3. ChromaDB Vector Database
4. Reciprocal Rank Fusion
5. Query Understanding
6. Arabic-English Query Translation
7. Opportunity Filtering
"""

import json
import math
import re
import sys
import unicodedata

from collections import Counter
from pathlib import Path

import numpy as np
import chromadb

from scipy.sparse import csr_matrix, load_npz

from nltk.corpus import stopwords, wordnet
from nltk import pos_tag
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer

try:
    from .cosine_similarity import cosine_scores
except ImportError:
    from cosine_similarity import cosine_scores
# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "data" / "opportunities_lemmatized.json"

INDEX_DIR = BASE_DIR / "data" / "index"

RETRIEVAL_DIR = BASE_DIR / "data" / "retrieval"

VOCAB_FILE = INDEX_DIR / "vocabulary.json"

DOC_IDS_FILE = INDEX_DIR / "document_ids.json"

IDF_FILE = RETRIEVAL_DIR / "idf_scores.json"

TFIDF_FILE = RETRIEVAL_DIR / "tfidf_matrix.npz"

SEMANTIC_DIR = BASE_DIR / "src" / "semantic"

CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

COLLECTION_NAME = "opportunityhub"


# ============================================================
# SEMANTIC MODULES
# ============================================================

SEMANTIC_DIR = BASE_DIR / "src" / "semantic"

if str(SEMANTIC_DIR) not in sys.path:
    sys.path.insert(0, str(SEMANTIC_DIR))

from semantic_search import SemanticSearch
from query_translator import translate_query
# ============================================================
# NLTK
# ============================================================

TOKENIZER = TreebankWordTokenizer()

LEMMATIZER = WordNetLemmatizer()


def get_stopwords():

    try:
        en = set(stopwords.words("english"))
    except LookupError:
        en = {
            "a", "an", "the", "and", "or", "for",
            "to", "of", "in", "on", "at", "with",
            "from", "by", "is", "are", "be", "as"
        }

    try:
        ar = set(stopwords.words("arabic"))
    except LookupError:
        ar = {
            "في", "من", "على", "الى", "إلى",
            "عن", "مع", "و", "او", "أو",
            "هذا", "هذه", "هو", "هي"
        }

    return en, ar


EN_STOP, AR_STOP = get_stopwords()


# ============================================================
# QUERY CORRECTIONS
# ============================================================

KNOWN_CORRECTIONS = {

    "paython": "python",
    "pyhton": "python",
    "pythn": "python",

    "devolper": "developer",
    "developr": "developer",

    "remoot": "remote",
    "remtoe": "remote",

    "analist": "analyst",
    "enginerr": "engineer",

}


# ============================================================
# QUERY INTENT PATTERNS
# ============================================================

REMOTE_PATTERNS = (
    r"\bremote\b",
    r"\bwork\s+from\s+home\b",
    r"\bwfh\b",
    r"\bfully\s+remote\b",
    r"عمل\s+عن\s+بعد",
    r"عن\s+بعد",
    r"من\s+المنزل",
    r"اونلاين",
    r"أونلاين",
)

REMOTE_QUERY_WORDS = {
    "remote", "work", "home", "wfh", "fully",
    "عمل", "عن", "بعد", "المنزل",
    "اونلاين", "أونلاين"
}


TYPE_PATTERNS = {

    "internship": (
        r"\bintern(?:ship)?s?\b",
        r"\btrainee\b",
        r"\btraining\b",
        r"تدريب",
        r"متدرب"
    ),

    "scholarship": (
        r"\bscholarships?\b",
        r"\bfellowships?\b",
        r"\bgrant\b",
        r"منحه",
        r"منحة",
        r"زماله",
        r"زمالة"
    ),

    "job": (
        r"\bjobs?\b",
        r"\bemployment\b",
        r"\bvacanc(?:y|ies)\b",
        r"وظيفه",
        r"وظيفة",
        r"عمل"
    )

}


TYPE_QUERY_WORDS = {
    "intern", "interns", "internship",
    "internships", "trainee", "training",
    "scholarship", "scholarships",
    "fellowship", "fellowships",
    "grant", "grants", "job", "jobs",
    "employment", "vacancy", "vacancies",
    "تدريب", "متدرب", "منحه", "منحة",
    "زماله", "زمالة", "وظيفه", "وظيفة"
}


LEVEL_PATTERNS = {

    "fresh-grad": (
        r"\bfresh[ -]?grad(?:uate)?s?\b",
        r"\bgraduate\b",
        r"حديث التخرج",
        r"خريج جديد"
    ),

    "entry": (
        r"\bjunior\b",
        r"\bentry[ -]?level\b",
        r"مبتدئ",
        r"حديث التخرج"
    ),

    "experienced": (
        r"\bsenior\b",
        r"\blead\b",
        r"\bprincipal\b",
        r"\bmanager\b",
        r"\bexperienced\b",
        r"خبير",
        r"ذو خبره",
        r"ذو خبرة"
    )

}


LEVEL_QUERY_WORDS = {
    "junior", "senior", "lead", "principal",
    "manager", "experienced", "fresh",
    "graduate", "entry", "level"
}


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_arabic(text):

    text = unicodedata.normalize("NFKC", str(text))

    text = re.sub("[إأآٱ]", "ا", text)

    text = text.replace("ى", "ي")
    text = text.replace("ؤ", "و")
    text = text.replace("ئ", "ي")

    text = re.sub(r"[\u064B-\u065F\u0670ـ]", "", text)

    return text.casefold()


# ============================================================
# TOKENIZATION AND PREPROCESSING
# ============================================================

def preprocess_query(query):

    normalized = normalize_arabic(query)

    tokens = []

    for token in TOKENIZER.tokenize(normalized):

        token = token.strip(".,!?;:()[]{}\"'`“”‘’")

        if not token:
            continue

        if not any(
            unicodedata.category(c)[0] in ("L", "N")
            for c in token
        ):
            continue

        if token in EN_STOP or token in AR_STOP:
            continue

        tokens.append(token)

    # English lemmatization

    positions = [
        i for i, token in enumerate(tokens)
        if token.isascii() and token.isalpha()
    ]

    words = [tokens[i] for i in positions]

    if words:

        try:

            tagged = pos_tag(words)

            for i, (word, tag) in zip(positions, tagged):

                pos = (
                    wordnet.ADJ if tag.startswith("J")
                    else wordnet.VERB if tag.startswith("V")
                    else wordnet.ADV if tag.startswith("R")
                    else wordnet.NOUN
                )

                tokens[i] = LEMMATIZER.lemmatize(
                    word,
                    pos=pos
                )

        except LookupError:
            pass

    return tokens


# ============================================================
# LOAD VOCABULARY
# ============================================================

def load_vocabulary():

    with VOCAB_FILE.open(encoding="utf-8") as file:
        obj = json.load(file)

    if isinstance(obj, dict):

        if all(isinstance(v, int) for v in obj.values()):
            return obj

        if all(str(k).isdigit() for k in obj):
            return {
                v: int(k)
                for k, v in obj.items()
            }

    if isinstance(obj, list):

        return {
            term: index
            for index, term in enumerate(obj)
        }

    raise ValueError("Unsupported vocabulary format")


# ============================================================
# LOAD IDF
# ============================================================

def load_idf(vocabulary):

    with IDF_FILE.open(encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):

        arr = np.zeros(
            len(vocabulary),
            dtype=np.float64
        )

        for term, index in vocabulary.items():

            if term in data:
                arr[index] = float(data[term])

        return arr

    arr = np.asarray(data, dtype=np.float64)

    if len(arr) != len(vocabulary):
        raise ValueError("IDF size does not match vocabulary")

    return arr


# ============================================================
# LOAD PROJECT DATA
# ============================================================

def load_data():

    required_files = (
        DATA_FILE,
        VOCAB_FILE,
        DOC_IDS_FILE,
        IDF_FILE,
        TFIDF_FILE
    )

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Missing index/data file: {path}"
            )

    with DATA_FILE.open(encoding="utf-8") as file:
        docs = json.load(file)

    with DOC_IDS_FILE.open(encoding="utf-8") as file:
        ids = json.load(file)

    vocabulary = load_vocabulary()

    idf = load_idf(vocabulary)

    matrix = load_npz(TFIDF_FILE).tocsr()

    if (
        matrix.shape != (len(vocabulary), len(ids))
        or len(docs) != len(ids)
    ):

        raise ValueError(
            "Index dimensions do not match the dataset."
        )

    for i, doc in enumerate(docs):

        if str(doc.get("id")) != str(ids[i]):

            raise ValueError(
                f"Document order mismatch at row {i}."
            )

    return docs, ids, vocabulary, idf, matrix


# ============================================================
# SPELL CORRECTION
# ============================================================

def correct_query_tokens(tokens, vocabulary):

    corrected = []

    changes = {}

    for token in tokens:

        if token in vocabulary:

            corrected.append(token)

        elif (
            token in KNOWN_CORRECTIONS
            and KNOWN_CORRECTIONS[token] in vocabulary
        ):

            replacement = KNOWN_CORRECTIONS[token]

            corrected.append(replacement)

            changes[token] = replacement

        else:

            corrected.append(token)

    return corrected, changes


# ============================================================
# QUERY UNDERSTANDING
# ============================================================

def detect_intent(query, vocabulary):

    normalized = normalize_arabic(query)

    wants_remote = any(
        re.search(pattern, normalized)
        for pattern in REMOTE_PATTERNS
    )

    detected_type = None

    for kind, patterns in TYPE_PATTERNS.items():

        if any(
            re.search(pattern, normalized)
            for pattern in patterns
        ):

            detected_type = kind
            break

    detected_level = None

    for level, patterns in LEVEL_PATTERNS.items():

        if any(
            re.search(pattern, normalized)
            for pattern in patterns
        ):

            detected_level = level
            break

    content = normalized

    for pattern in REMOTE_PATTERNS:
        content = re.sub(pattern, " ", content)

    for patterns in TYPE_PATTERNS.values():

        for pattern in patterns:
            content = re.sub(pattern, " ", content)

    for patterns in LEVEL_PATTERNS.values():

        for pattern in patterns:
            content = re.sub(pattern, " ", content)

    tokens, changes = correct_query_tokens(
        preprocess_query(content),
        vocabulary
    )

    tokens = [
        token for token in tokens
        if token not in REMOTE_QUERY_WORDS
        and token not in TYPE_QUERY_WORDS
        and token not in LEVEL_QUERY_WORDS
    ]

    return {
        "remote": wants_remote,
        "type": detected_type,
        "level": detected_level,
        "content_tokens": tokens,
        "corrections": changes
    }


# ============================================================
# QUERY VECTOR
# ============================================================

def build_query_vector(tokens, vocabulary, idf):

    counts = Counter(
        token for token in tokens
        if token in vocabulary
    )

    if not counts:

        return csr_matrix(
            (1, len(vocabulary)),
            dtype=np.float64
        )

    indices = []
    values = []

    for term, count in counts.items():

        index = vocabulary[term]

        indices.append(index)

        values.append(
            (1 + math.log(count)) * idf[index]
        )

    vec = csr_matrix(
        (
            np.asarray(values),
            (
                np.zeros(len(indices), dtype=int),
                indices
            )
        ),
        shape=(1, len(vocabulary))
    )

    norm = np.sqrt(vec.multiply(vec).sum())

    return vec / norm if norm else vec


# ============================================================
# FIELD MATCHING
# ============================================================

def field_terms(doc, fields):

    output = set()

    for field in fields:

        value = doc.get(field, [])

        if isinstance(value, str):

            output.update(
                preprocess_query(value)
            )

        elif isinstance(value, list):

            for item in value:

                if isinstance(item, str) and item.strip():

                    output.update(
                        preprocess_query(item)
                    )

    return output


def coverage(query_terms, document_terms):

    if not query_terms:
        return 0.0

    return (
        sum(term in document_terms for term in query_terms)
        / len(query_terms)
    )


def is_remote(doc):

    value = doc.get("remote")

    if value is True:
        return True

    return (
        isinstance(value, str)
        and value.strip().casefold() in {
            "true", "yes", "1"
        }
    )


# ============================================================
# RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(
    lexical_rank,
    semantic_rank,
    k=60
):

    scores = {}

    for doc_index, rank in lexical_rank.items():

        scores[doc_index] = (
            scores.get(doc_index, 0.0)
            + 1.0 / (k + rank)
        )

    for doc_index, rank in semantic_rank.items():

        scores[doc_index] = (
            scores.get(doc_index, 0.0)
            + 1.0 / (k + rank)
        )

    return scores


# ============================================================
# MAIN SEARCH ENGINE
# ============================================================

class OpportunitySearch:

    def __init__(self):

        print("Loading OpportunityHub Hybrid Search Engine...")

        (
            self.documents,
            self.document_ids,
            self.vocabulary,
            self.idf,
            self.tfidf_matrix
        ) = load_data()

        print("Keyword Search loaded.")

        # Connect to ChromaDB

        self.chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        self.semantic_collection = (
            self.chroma_client.get_collection(
                COLLECTION_NAME
            )
        )

        # Load embedding model once

        self.semantic_model = SemanticSearch()

        # Map document IDs to dataset positions

        self.id_to_index = {
            str(doc_id): index
            for index, doc_id in enumerate(self.document_ids)
        }

        print("Semantic Search loaded.")

        print("\nHybrid Search Engine ready!")

        print("Documents:", len(self.documents))

        print("Vocabulary:", len(self.vocabulary))

        print(
            "Semantic documents:",
            self.semantic_collection.count()
        )

    # ========================================================
    # SEMANTIC SEARCH
    # ========================================================

    def semantic_search(self, query, top_k=500):

        translated_query = translate_query(query)

        embedding = self.semantic_model.encode_query(
            translated_query
        ).tolist()

        count = self.semantic_collection.count()

        if count == 0:
            return {}, translated_query

        results = self.semantic_collection.query(

            query_embeddings=[embedding],

            n_results=min(top_k, count)

        )

        semantic_rank = {}

        ids = results.get("ids", [[]])[0]

        for rank, document_id in enumerate(ids, 1):

            index = self.id_to_index.get(str(document_id))

            if index is not None:

                semantic_rank[index] = rank

        return semantic_rank, translated_query

    # ========================================================
    # SEARCH
    # ========================================================

    def search(
        self,
        query,
        top_k=10,
        remote_only=None,
        opportunity_type=None,
        country=None
    ):

        if not isinstance(query, str) or not query.strip():
            return []

        # ----------------------------------------------------
        # Query Understanding
        # ----------------------------------------------------

        intent = detect_intent(
            query,
            self.vocabulary
        )

        requested_type = (
            opportunity_type
            or intent["type"]
        )

        requested_level = intent["level"]

        # ----------------------------------------------------
        # Translate Arabic Query
        # ----------------------------------------------------

        translated_query = translate_query(query)

        translated_intent = detect_intent(
            translated_query,
            self.vocabulary
        )

        original_terms = intent["content_tokens"]

        translated_terms = translated_intent["content_tokens"]

        terms = list(
            dict.fromkeys(
                original_terms + translated_terms
            )
        )

        # ----------------------------------------------------
        # Check Filters
        # ----------------------------------------------------

        has_filter = bool(
            intent["remote"]
            or remote_only is not None
            or requested_type
            or requested_level
            or country
        )

        if not terms and not has_filter:
            return []

        # ----------------------------------------------------
        # Keyword Search
        # ----------------------------------------------------

        query_vector = build_query_vector(
            terms,
            self.vocabulary,
            self.idf
        )

        if query_vector.nnz:

            lexical_scores = cosine_scores(
                query_vector,
                self.tfidf_matrix
            )

        else:

            lexical_scores = np.zeros(
                len(self.documents)
            )

        # ----------------------------------------------------
        # Semantic Search
        # ----------------------------------------------------

        semantic_rank, translated_query = (
            self.semantic_search(query)
        )

        # ----------------------------------------------------
        # Field-Aware Scoring
        # ----------------------------------------------------

        field_scores = {}

        title_scores = {}

        matched_titles = {}

        matched_skills = {}

        candidate_indices = set()

        if query_vector.nnz:

            lexical_order = np.argsort(
                -lexical_scores
            )

            for index in lexical_order[:1000]:

                if lexical_scores[index] > 0:

                    candidate_indices.add(int(index))

        candidate_indices.update(
            semantic_rank.keys()
        )

        # Include documents for filter-only searches

        if not terms:

            candidate_indices = set(
                range(len(self.documents))
            )

        # ----------------------------------------------------
        # Calculate Field Scores
        # ----------------------------------------------------

        for index in candidate_indices:

            doc = self.documents[index]

            searchable_terms = set()

            title_terms = field_terms(
                doc,
                [
                    "title_lemmas",
                    "title_filtered_tokens"
                ]
            )

            requirements_terms = field_terms(
                doc,
                [
                    "requirements_lemmas",
                    "requirements_filtered_tokens"
                ]
            )

            tags_terms = field_terms(
                doc,
                [
                    "tags_lemmas",
                    "tags_filtered_tokens"
                ]
            )

            description_terms = field_terms(
                doc,
                [
                    "description_lemmas",
                    "description_filtered_tokens"
                ]
            )

            organization_terms = field_terms(
                doc,
                [
                    "organization_lemmas",
                    "organization_filtered_tokens"
                ]
            )

            searchable_terms.update(title_terms)
            searchable_terms.update(requirements_terms)
            searchable_terms.update(tags_terms)
            searchable_terms.update(description_terms)
            searchable_terms.update(organization_terms)

            # ------------------------------------------------
            # Strict Filters
            # ------------------------------------------------

            if (
                intent["remote"] or remote_only is True
            ) and not is_remote(doc):

                continue

            if remote_only is False and is_remote(doc):
                continue

            if requested_type:

                actual_type = str(
                    doc.get("type", "")
                ).casefold()

                if actual_type != requested_type.casefold():
                    continue

            if country:

                actual_country = str(
                    doc.get("country", "")
                ).casefold()

                if country.casefold() not in actual_country:
                    continue

            if requested_level:

                actual_level = str(
                    doc.get("level", "")
                ).casefold()

                if requested_level == "experienced":

                    if actual_level not in {
                        "experienced", "any"
                    }:
                        continue

                elif requested_level in {
                    "entry", "fresh-grad"
                }:

                    allowed = {
                        "undergraduate",
                        "fresh-grad",
                        "any"
                    }

                    if actual_level not in allowed:
                        continue

            # ------------------------------------------------
            # Field Scoring
            # ------------------------------------------------

            if terms:

                title_score = coverage(
                    terms,
                    title_terms
                )

                requirements_score = coverage(
                    terms,
                    requirements_terms
                )

                tags_score = coverage(
                    terms,
                    tags_terms
                )

                description_score = coverage(
                    terms,
                    description_terms
                )

                organization_score = coverage(
                    terms,
                    organization_terms
                )

                field_score = (
                    0.55 * title_score
                    + 0.20 * requirements_score
                    + 0.10 * tags_score
                    + 0.12 * description_score
                    + 0.03 * organization_score
                )

                # Do not require exact matching of every term.
                # Semantic results can still contribute.

                if field_score == 0 and lexical_scores[index] == 0:
                    if index not in semantic_rank:
                        continue

                field_scores[index] = field_score

                title_scores[index] = title_score

                matched_titles[index] = [
                    term for term in terms
                    if term in title_terms
                ]

                matched_skills[index] = [
                    term for term in terms
                    if (
                        term in requirements_terms
                        or term in tags_terms
                    )
                ]

            else:

                field_scores[index] = 0.0

                title_scores[index] = 0.0

                matched_titles[index] = []

                matched_skills[index] = []

        # ----------------------------------------------------
        # Build Lexical Ranking
        # ----------------------------------------------------

        lexical_candidates = {}

        for index in candidate_indices:

            if index not in field_scores:
                continue

            field_score = field_scores[index]

            title_score = title_scores[index]

            lexical_score = float(
                lexical_scores[index]
            )

            combined = (
                0.45 * lexical_score
                + 0.55 * field_score
            )

            combined *= (
                0.20 + 0.80 * title_score
            )

            if combined > 0:

                lexical_candidates[index] = combined

        lexical_order = sorted(
            lexical_candidates,
            key=lambda i: lexical_candidates[i],
            reverse=True
        )

        lexical_rank = {
            index: rank
            for rank, index in enumerate(
                lexical_order,
                1
            )
        }

        # ----------------------------------------------------
        # Filter Semantic Ranking
        # ----------------------------------------------------

        filtered_semantic = {}

        for index, rank in semantic_rank.items():

            if index in field_scores:

                filtered_semantic[index] = rank

        # ----------------------------------------------------
        # Reciprocal Rank Fusion
        # ----------------------------------------------------

        rrf_scores = reciprocal_rank_fusion(
            lexical_rank,
            filtered_semantic
        )

        # ----------------------------------------------------
        # Final Results
        # ----------------------------------------------------

        results = []

        for index, rrf_score in rrf_scores.items():

            if index not in field_scores:
                continue

            doc = self.documents[index]

            lexical_score = float(
                lexical_scores[index]
            )

            field_score = field_scores[index]

            semantic_position = filtered_semantic.get(
                index
            )

            lexical_position = lexical_rank.get(
                index
            )

            results.append({

                "score": float(rrf_score),

                "tfidf_score": lexical_score,

                "field_score": field_score,

                "semantic_rank": semantic_position,

                "lexical_rank": lexical_position,

                "matched_title_terms": matched_titles[index],

                "matched_skill_terms": matched_skills[index],

                "query_corrections": intent["corrections"],

                "remote_filter_applied": (
                    intent["remote"] or remote_only is True
                ),

                "detected_type": requested_type,

                "detected_level": requested_level,

                "translated_query": translated_query,

                "document": doc

            })

        results.sort(
            key=lambda item: (
                item["score"],
                len(item["matched_title_terms"])
            ),
            reverse=True
        )

        return results[:max(1, int(top_k))]


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(query, results):

    print("\n" + "=" * 75)

    print("OPPORTUNITYHUB - MULTILINGUAL HYBRID SEARCH")

    print("=" * 75)

    print(f"Query: {query}")

    print(f"Results found: {len(results)}")

    if not results:

        print("\nNo matching opportunities found.")

        return

    first = results[0]

    print(
        "\nDetected intent:",
        f"type={first.get('detected_type') or 'any'},",
        f"level={first.get('detected_level') or 'any'},",
        f"remote={first.get('remote_filter_applied')}"
    )

    if first.get("translated_query") != query:

        print(
            "Translated query:",
            first["translated_query"]
        )

    for rank, item in enumerate(results, 1):

        doc = item["document"]

        print("\n" + "-" * 75)

        print(
            f"RANK: {rank} | "
            f"RRF Score: {item['score']:.5f}"
        )

        print(
            f"TF-IDF: {item['tfidf_score']:.4f} | "
            f"Field: {item['field_score']:.4f}"
        )

        print(
            "Lexical Rank:",
            item["lexical_rank"]
        )

        print(
            "Semantic Rank:",
            item["semantic_rank"]
        )

        print(
            "Matched title terms:",
            ", ".join(item["matched_title_terms"]) or "None"
        )

        print(
            "Matched skills:",
            ", ".join(item["matched_skill_terms"]) or "None"
        )

        if item["query_corrections"]:

            print(
                "Corrections:",
                item["query_corrections"]
            )

        for label, key in (

            ("Title", "title"),

            ("Organization", "organization"),

            ("Country", "country"),

            ("Type", "type"),

            ("Level", "level"),

            ("Field", "field"),

            ("Remote", "remote"),

            ("Deadline", "deadline")

        ):

            print(
                f"{label}: {doc.get(key, 'N/A')}"
            )

        description = re.sub(
            r"\s+",
            " ",
            str(doc.get("description", ""))
        )

        print(
            "Description:",
            description[:350]
            + ("..." if len(description) > 350 else "")
        )

        print(
            "Application URL:",
            doc.get("url", "N/A")
        )

    print("\n" + "=" * 75)


# ============================================================
# MAIN
# ============================================================

def main():

    try:

        engine = OpportunitySearch()

        while True:

            query = input(
                "\nSearch (type exit to stop): "
            ).strip()

            if query.casefold() in {
                "exit", "quit"
            }:

                print("Goodbye!")

                break

            if query:

                results = engine.search(
                    query,
                    top_k=10
                )

                display_results(
                    query,
                    results
                )

    except Exception as error:

        print("\nERROR:", error)

        raise


if __name__ == "__main__":

    main()