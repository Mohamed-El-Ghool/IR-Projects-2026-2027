import argparse
import os
import sys

from src.config import DATA_DIR, DOCUMENTS_JSON
from src.crawler import crawl_documents, load_documents
from src.engine import SemanticSearch, build_engine, build_index_files, method_label, run_search
from src.evaluation import run_evaluation, run_optimization


def cli_search(query, mode, top_k):
    docs = load_documents()
    eng = build_engine(docs)
    sem = SemanticSearch(docs) if mode != "keyword" else None
    print(f"\n{method_label(eng, mode)}\nquery: {query}\n")
    for r in run_search(eng, sem, query, mode, top_k):
        print(f"{r['rank']:>2}. [{r['score']:.4f}] {r['title']}\n    {r['url']}\n    {r['preview']}\n")


def main():
    ap = argparse.ArgumentParser(description="SENTINEL - Cyber Security IR Search Engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("crawl")
    sub.add_parser("build")
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--mode", default="hybrid", choices=["keyword", "semantic", "hybrid"])
    s.add_argument("--top", type=int, default=5)
    e = sub.add_parser("evaluate")
    e.add_argument("--semantic", action="store_true")
    sub.add_parser("optimize")
    sub.add_parser("all")
    sv = sub.add_parser("serve")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    if a.cmd == "crawl":
        crawl_documents()
    elif a.cmd == "build":
        build_index_files()
    elif a.cmd == "search":
        cli_search(a.query, a.mode, a.top)
    elif a.cmd == "evaluate":
        run_evaluation(a.semantic)
    elif a.cmd == "optimize":
        run_optimization()
    elif a.cmd == "all":
        if not os.path.exists(DOCUMENTS_JSON):
            crawl_documents()
        run_optimization()
        build_index_files()
        run_evaluation()
        print("\nDone. Run: python main.py serve")
    elif a.cmd == "serve":
        if not os.path.exists(DOCUMENTS_JSON):
            sys.exit("No documents yet - run: python main.py all")
        import uvicorn
        from backend.app import create_app
        print(f"Open http://{a.host}:{a.port}")
        uvicorn.run(create_app(), host=a.host, port=a.port)


if __name__ == "__main__":
    main()