import json
import math

from .config import BEST_CONFIG_JSON, EVAL_JSON
from .crawler import load_documents
from .engine import SearchEngine, SemanticSearch, build_engine, search_hybrid

TEST_QUERIES = [
    ("what is malware and how does it infect computers", {"malware", "ransomware"}),
    ("fraudulent emails that trick users into giving their passwords", {"phishing"}),
    ("encrypting victim files and demanding a bitcoin payment", {"ransomware"}),
    ("network barrier that filters incoming and outgoing traffic", {"firewall"}),
    ("protecting data with cryptographic keys and ciphers", {"encryption"}),
    ("flooding a server with requests to make it unavailable", {"dos_attack"}),
    ("inserting malicious SQL statements into database queries", {"sql_injection"}),
    ("detecting suspicious network activity and raising alerts", {"intrusion_detection"}),
    ("using a second factor such as a one-time code to log in", {"mfa"}),
    ("overview of protecting computer systems from cyber attacks", {"computer_security"}),
    ("software that damages or spies on a system", {"malware", "ransomware"}),
    ("denial of service attack and firewall protection", {"dos_attack", "firewall"}),
    ("authentication and login security with multiple factors", {"mfa"}),
    ("vulnerabilities in web applications and databases", {"sql_injection", "computer_security"}),
]

OPTIMIZE_CONFIGS = [
    {"name": "stem + stopwords + TF-IDF", "use_stem": True, "use_stop": True, "scorer": "tfidf"},
    {"name": "NO stem + stopwords + TF-IDF", "use_stem": False, "use_stop": True, "scorer": "tfidf"},
    {"name": "stem + NO stopwords + TF-IDF", "use_stem": True, "use_stop": False, "scorer": "tfidf"},
    {"name": "NO stem + NO stopwords + TF-IDF", "use_stem": False, "use_stop": False, "scorer": "tfidf"},
    {"name": "stem + stopwords + BM25", "use_stem": True, "use_stop": True, "scorer": "bm25"},
]


def _metrics_for_ranking(ranked_ids, relevant, k_small=3, k_big=5):
    rel_total = len(relevant)

    def p_at(k):
        return sum(1 for d in ranked_ids[:k] if d in relevant) / k

    def r_at(k):
        return sum(1 for d in ranked_ids[:k] if d in relevant) / rel_total if rel_total else 0.0

    p3, r3 = p_at(k_small), r_at(k_small)
    p5, r5 = p_at(k_big), r_at(k_big)
    f1_3 = (2 * p3 * r3 / (p3 + r3)) if (p3 + r3) else 0.0
    f1_5 = (2 * p5 * r5 / (p5 + r5)) if (p5 + r5) else 0.0

    dcg = sum((1 if d in relevant else 0) / math.log2(i + 2) for i, d in enumerate(ranked_ids[:k_big]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(rel_total, k_big)))
    ndcg = dcg / ideal if ideal else 0.0

    hits, prec_sum = 0, 0.0
    for pos, d in enumerate(ranked_ids, 1):
        if d in relevant:
            hits += 1
            prec_sum += hits / pos
    ap = prec_sum / rel_total if rel_total else 0.0

    rr = 0.0
    for pos, d in enumerate(ranked_ids, 1):
        if d in relevant:
            rr = 1.0 / pos
            break

    return {
        f"P@{k_small}": p3, f"R@{k_small}": r3, f"F1@{k_small}": f1_3,
        f"P@{k_big}": p5, f"R@{k_big}": r5, f"F1@{k_big}": f1_5,
        "NDCG@5": ndcg, "AP": ap, "RR": rr
    }


def evaluate(rank_fn, docs, verbose=False):
    slug_to_id = {d["slug"]: d["id"] for d in docs}
    per_query, rows = [], []
    for query, rel_slugs in TEST_QUERIES:
        relevant = {slug_to_id[s] for s in rel_slugs if s in slug_to_id}
        if not relevant:
            continue
        m = _metrics_for_ranking(rank_fn(query), relevant)
        per_query.append({"query": query, **m})
        rows.append(m)
        if verbose:
            print(f"  P@3={m['P@3']:.2f} R@3={m['R@3']:.2f} F1@3={m['F1@3']:.2f} NDCG@5={m['NDCG@5']:.2f} AP={m['AP']:.2f} RR={m['RR']:.2f} | {query}")
    n = max(len(rows), 1)
    keys = ["P@3", "R@3", "F1@3", "P@5", "R@5", "F1@5", "NDCG@5"]
    summary = {k: sum(r[k] for r in rows) / n for k in keys}
    summary["MAP"] = sum(r["AP"] for r in rows) / n
    summary["MRR"] = sum(r["RR"] for r in rows) / n
    summary["queries"] = len(rows)
    return summary, per_query


def _print_summary(name, s):
    print(f"{name:<34} P@3={s['P@3']:.3f}  R@3={s['R@3']:.3f}  F1@3={s['F1@3']:.3f}  "
          f"NDCG@5={s['NDCG@5']:.3f}  MAP={s['MAP']:.3f}  MRR={s['MRR']:.3f}")


def run_evaluation(with_semantic=False):
    docs = load_documents()
    eng = build_engine(docs)
    kw_summary, per_query = evaluate(
        lambda q: [d for d, _ in SearchEngine.rank(eng.keyword_scores(q))], docs, verbose=True)
    _print_summary("KEYWORD", kw_summary)
    out = {"keyword": {"summary": kw_summary, "per_query": per_query}}

    if with_semantic:
        sem = SemanticSearch(docs)
        sem_summary, _ = evaluate(
            lambda q: [d for d, _ in SearchEngine.rank(sem.scores(q)[0], only_positive=False)], docs)
        hyb_summary, _ = evaluate(
            lambda q: [r["doc_id"] for r in search_hybrid(eng, sem, q, top_k=len(docs))], docs)
        _print_summary("SEMANTIC", sem_summary)
        _print_summary("HYBRID", hyb_summary)
        out["semantic"], out["hybrid"] = {"summary": sem_summary}, {"summary": hyb_summary}

    with open(EVAL_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return out


def run_optimization():
    docs = load_documents()
    results = []
    for cfg in OPTIMIZE_CONFIGS:
        eng = SearchEngine(docs, cfg["use_stem"], cfg["use_stop"], cfg["scorer"])
        summary, _ = evaluate(lambda q, e=eng: [d for d, _ in SearchEngine.rank(e.keyword_scores(q))], docs)
        results.append((cfg, summary, eng.vocabulary_size))
        _print_summary(cfg["name"], summary)
    best_cfg, best_sum, _ = max(results, key=lambda r: (r[1]["MAP"], r[1]["MRR"], r[1]["P@3"]))
    print(f"\nBEST SETTING -> {best_cfg['name']} (MAP={best_sum['MAP']:.3f}, MRR={best_sum['MRR']:.3f})")
    with open(BEST_CONFIG_JSON, "w", encoding="utf-8") as fh:
        json.dump({**best_cfg, "summary": best_sum,
                   "all": [{"name": c["name"], **s} for c, s, _ in results]}, fh, indent=2)
    return best_cfg