import sys
import csv
from pathlib import Path
from collections import Counter

import numpy as np

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(BASE_DIR))

from src.retrieval.search import (
    OpportunitySearch,
    detect_intent,
    build_query_vector,
    cosine_scores,
    translate_query
)

EVALUATION_DIR = BASE_DIR / "data" / "evaluation"

EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

POOL_FILE = EVALUATION_DIR / "candidate_pool.csv"
METRICS_FILE = EVALUATION_DIR / "evaluation_results.csv"
REPORT_FILE = EVALUATION_DIR / "evaluation_report.txt"

TOP_K = 10

QUERIES = [
    "Python Developer",
    "Data Analyst",
    "Machine Learning",
    "Web Developer",
    "Data Scientist",
    "مطور بايثون",
    "محلل بيانات",
    "تعلم الآلة"
]

SYSTEMS = ["Keyword", "Semantic", "Hybrid"]


# ============================================================
# SEARCH SYSTEMS
# ============================================================

def keyword_search(engine, query):

    intent = detect_intent(query, engine.vocabulary)

    translated = translate_query(query)

    translated_intent = detect_intent(
        translated,
        engine.vocabulary
    )

    terms = list(dict.fromkeys(
        intent["content_tokens"]
        + translated_intent["content_tokens"]
    ))

    query_vector = build_query_vector(
        terms,
        engine.vocabulary,
        engine.idf
    )

    if query_vector.nnz == 0:
        return []

    scores = cosine_scores(
        query_vector,
        engine.tfidf_matrix
    )

    ranked = np.argsort(-scores)

    results = []

    for index in ranked:

        if scores[index] <= 0:
            break

        results.append(int(index))

        if len(results) >= TOP_K:
            break

    return results


def semantic_search(engine, query):

    ranks, _ = engine.semantic_search(
        query,
        top_k=TOP_K
    )

    return sorted(
        ranks,
        key=lambda index: ranks[index]
    )


def hybrid_search(engine, query):

    results = engine.search(
        query,
        top_k=TOP_K
    )

    return [
        engine.id_to_index[str(item["document"]["id"])]
        for item in results
    ]


# ============================================================
# STEP 1: BUILD CANDIDATE POOL
# ============================================================

def prepare_candidate_pool(engine):

    print("\nPreparing Candidate Pool...")

    all_rows = []

    for query in QUERIES:

        print("\nQuery:", query)

        rankings = {
            "Keyword": keyword_search(engine, query),
            "Semantic": semantic_search(engine, query),
            "Hybrid": hybrid_search(engine, query)
        }

        candidates = {}

        for system, indices in rankings.items():

            for rank, index in enumerate(indices, 1):

                doc = engine.documents[index]
                doc_id = str(doc["id"])

                if doc_id not in candidates:

                    candidates[doc_id] = {
                        "query": query,
                        "document_id": doc_id,
                        "title": doc.get("title", ""),
                        "type": doc.get("type", ""),
                        "field": doc.get("field", ""),
                        "level": doc.get("level", ""),
                        "country": doc.get("country", ""),
                        "remote": doc.get("remote", ""),
                        "tags": str(doc.get("tags", "")),
                        "description": str(
                            doc.get("description", "")
                        )[:500],
                        "url": doc.get("url", ""),
                        "keyword_rank": "",
                        "semantic_rank": "",
                        "hybrid_rank": "",
                        "relevance": ""
                    }

                candidates[doc_id][
                    system.lower() + "_rank"
                ] = rank

        all_rows.extend(candidates.values())

        print("Keyword:", len(rankings["Keyword"]))
        print("Semantic:", len(rankings["Semantic"]))
        print("Hybrid:", len(rankings["Hybrid"]))
        print("Unique candidates:", len(candidates))

    if not all_rows:
        print("\nNo candidates found.")
        return False

    with POOL_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(all_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print("\nCandidate Pool created:")
    print(POOL_FILE)

    print("\nTotal candidates:", len(all_rows))

    return True


# ============================================================
# METRICS
# ============================================================

def precision_at_k(ranked, relevant, k):

    if k <= 0:
        return 0.0

    hits = sum(
        doc_id in relevant
        for doc_id in ranked[:k]
    )

    return hits / k


def recall_at_k(ranked, relevant, k):

    if not relevant:
        return 0.0

    hits = sum(
        doc_id in relevant
        for doc_id in ranked[:k]
    )

    return hits / len(relevant)


def f1_score(precision, recall):

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def average_precision(ranked, relevant):

    if not relevant:
        return 0.0

    hits = 0
    precision_sum = 0.0

    for rank, doc_id in enumerate(ranked, 1):

        if doc_id in relevant:

            hits += 1
            precision_sum += hits / rank

    return precision_sum / len(relevant)


def reciprocal_rank(ranked, relevant):

    for rank, doc_id in enumerate(ranked, 1):

        if doc_id in relevant:
            return 1 / rank

    return 0.0


def ndcg_at_k(ranked, relevant, k):

    dcg = 0.0

    for rank, doc_id in enumerate(ranked[:k], 1):

        if doc_id in relevant:
            dcg += 1 / np.log2(rank + 1)

    ideal_hits = min(len(relevant), k)

    idcg = sum(
        1 / np.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg


# ============================================================
# STEP 2: LOAD MANUAL RELEVANCE LABELS
# ============================================================

def load_candidate_pool():

    with POOL_FILE.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def evaluate(rows):

    grouped = {}

    for row in rows:

        query = row["query"]

        grouped.setdefault(query, []).append(row)

    results = []

    for query, documents in grouped.items():

        relevant = {
            row["document_id"]
            for row in documents
            if row["relevance"].strip() == "1"
        }

        if not relevant:
            print(
                "\nSkipping query without relevant labels:",
                query
            )
            continue

        for system in SYSTEMS:

            rank_field = system.lower() + "_rank"

            ranked_rows = [
                row for row in documents
                if row[rank_field].strip()
            ]

            ranked_rows.sort(
                key=lambda row: float(row[rank_field])
            )

            ranked = [
                row["document_id"]
                for row in ranked_rows
            ]

            precision = precision_at_k(
                ranked, relevant, TOP_K
            )

            recall = recall_at_k(
                ranked, relevant, TOP_K
            )

            results.append({
                "query": query,
                "system": system,
                "relevant_documents": len(relevant),
                "Precision@10": precision,
                "Recall@10": recall,
                "F1-Score": f1_score(
                    precision, recall
                ),
                "AP": average_precision(
                    ranked, relevant
                ),
                "RR": reciprocal_rank(
                    ranked, relevant
                ),
                "NDCG@10": ndcg_at_k(
                    ranked, relevant, TOP_K
                )
            })

    return results


# ============================================================
# STEP 3: SAVE RESULTS AND COMPARISON
# ============================================================

def save_results(results):

    if not results:
        print("\nNo evaluation results available.")
        return

    fields = list(results[0].keys())

    with METRICS_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(results)

    summary = {}

    for system in SYSTEMS:

        system_rows = [
            row for row in results
            if row["system"] == system
        ]

        if not system_rows:
            continue

        metrics = [
            "Precision@10",
            "Recall@10",
            "F1-Score",
            "AP",
            "RR",
            "NDCG@10"
        ]

        summary[system] = {
            metric: float(np.mean([
                row[metric]
                for row in system_rows
            ]))
            for metric in metrics
        }

    with REPORT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "OPPORTUNITYHUB - EVALUATION REPORT\n"
        )

        file.write("=" * 65 + "\n\n")

        file.write(
            f"Number of evaluated queries: "
            f"{len(set(row['query'] for row in results))}\n"
        )

        file.write(
            f"Evaluation cutoff: Top {TOP_K}\n\n"
        )

        file.write("SYSTEM COMPARISON\n")
        file.write("-" * 65 + "\n")

        metrics = [
            "Precision@10",
            "Recall@10",
            "F1-Score",
            "AP",
            "RR",
            "NDCG@10"
        ]

        file.write(
            f"{'Metric':<18}"
            + "".join(
                f"{system:<15}"
                for system in summary
            )
            + "\n"
        )

        for metric in metrics:

            file.write(
                f"{metric:<18}"
                + "".join(
                    f"{summary[system][metric]:<15.4f}"
                    for system in summary
                )
                + "\n"
            )

        file.write("\nCONCLUSION\n")
        file.write("-" * 65 + "\n")

        if summary:

            best_system = max(
                summary,
                key=lambda system: summary[system]["NDCG@10"]
            )

            file.write(
                f"{best_system} achieved the highest "
                "average NDCG@10 among the evaluated systems.\n"
            )

            file.write(
                "The results are based on manually judged "
                "relevance labels in the candidate pool.\n"
            )

        file.write(
            "\nNote: This is a pool-based evaluation. "
            "Recall is calculated against relevant documents "
            "identified in the judged candidate pool, not "
            "against every potentially relevant document "
            "in the complete dataset.\n"
        )

    print("\nEvaluation Results:")
    print("=" * 65)

    for system, values in summary.items():

        print("\n", system)

        for metric, value in values.items():

            print(f"{metric:<15}: {value:.4f}")

    print("\nFiles created:")
    print(METRICS_FILE)
    print(REPORT_FILE)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("OPPORTUNITYHUB - INFORMATION RETRIEVAL EVALUATION")
    print("=" * 65)

    if not POOL_FILE.exists():

        engine = OpportunitySearch()

        created = prepare_candidate_pool(engine)

        if created:

            print("\n" + "=" * 65)
            print("NEXT STEP: MANUAL RELEVANCE JUDGMENT")
            print("=" * 65)

            print(
                "\nOpen candidate_pool.csv in Excel."
            )

            print(
                "Set relevance = 1 for relevant documents."
            )

            print(
                "Set relevance = 0 for irrelevant documents."
            )

            print(
                "\nSave the CSV, then run this script again."
            )

        return

    rows = load_candidate_pool()

    missing = [
        row for row in rows
        if row["relevance"].strip() not in {"0", "1"}
    ]

    if missing:

        print("\nManual labeling is not finished.")

        print("Unlabeled candidates:", len(missing))

        print("\nOpen this file:")
        print(POOL_FILE)

        print(
            "\nEnter 1 for relevant and 0 for irrelevant "
            "in the relevance column."
        )

        print("\nRun this script again when finished.")

        return

    results = evaluate(rows)

    save_results(results)


if __name__ == "__main__":
    main()