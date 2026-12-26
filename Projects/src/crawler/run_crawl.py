"""
Run all crawlers, deduplicate, merge with previous run (incremental), save JSON + CSV, print stats.

    python run_crawl.py                 # full crawl
    python run_crawl.py --only remotive jobicy
"""
import argparse
import csv
import json
import logging
import os
from collections import Counter
from datetime import datetime, timezone

from sources import get_sources

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("crawler")

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
JSON_PATH = os.path.join(DATA_DIR, "opportunities.json")
CSV_PATH = os.path.join(DATA_DIR, "opportunities.csv")
TARGET = 700


def load_previous():
    if os.path.exists(JSON_PATH):
        with open(JSON_PATH, encoding="utf-8") as f:
            return {o["id"]: o for o in json.load(f)}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="run only these source names")
    args = ap.parse_args()
    os.makedirs(DATA_DIR, exist_ok=True)

    store = load_previous()
    before = len(store)
    new_count, per_source = 0, {}

    for name, fn in get_sources():
        if args.only and name not in args.only:
            continue
        try:
            items = fn()
        except Exception as e:                      # one broken source must not stop the rest
            log.error("Source %s failed: %s", name, e)
            continue
        per_source[name] = len(items)
        log.info("%-26s -> %d items", name, len(items))
        for o in items:
            if not o["title"] or not o["url"]:
                continue
            if o["id"] not in store:
                new_count += 1
            store[o["id"]] = o                      # upsert: new or refreshed

    today_ts = int(datetime.now(timezone.utc).timestamp())
    records = list(store.values())
    for o in records:
        o["is_open"] = o["deadline_ts"] >= today_ts   # expired scholarships get flagged, not deleted

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()) if records else [])
        w.writeheader()
        for o in records:
            w.writerow({**o, "tags": "|".join(o["tags"])})

    open_records = [o for o in records if o["is_open"]]
    print("\n================ CRAWL SUMMARY ================")
    print(f"Previously stored : {before}")
    print(f"New this run      : {new_count}")
    print(f"Total stored      : {len(records)}   (open: {len(open_records)})")
    print("Per source        :", per_source)
    for key in ("type", "field", "language", "level", "remote", "source"):
        print(f"By {key:9}      :", dict(Counter(o[key] for o in records).most_common()))
    print(f"Target {TARGET}+       :", "REACHED" if len(records) >= TARGET else "NOT reached, add sources/pages")


if __name__ == "__main__":
    main()
