import json
import os
import re
import time

from .config import DOCS_DIR, DOCUMENTS_JSON, HEADERS, MIN_WORDS_PER_DOC, NUM_DOCS, SEEDS, WORDS_PER_DOC


def _fetch(url, retries=3):
    import requests
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.content
            last = f"HTTP {r.status_code}"
        except Exception as e:
            last = str(e)
        time.sleep(1.5 * (attempt + 1))
    print(f"   ! failed to fetch {url}: {last}")
    return None


def _clean(text):
    text = re.sub(r"\[[^\]]{1,15}\]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _parse_page(html):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    title = soup.find("h1")
    title = title.get_text(strip=True) if title else (soup.title.string if soup.title else "")
    content = soup.find("div", id="mw-content-text")
    paragraphs, links = [], []
    if content:
        for p in content.find_all("p"):
            txt = _clean(p.get_text(" "))
            if len(txt.split()) >= 8:
                paragraphs.append(txt)
            for a in p.find_all("a", href=True):
                h = a["href"]
                if h.startswith("/wiki/") and ":" not in h and "#" not in h:
                    links.append("https://en.wikipedia.org" + h)
    return title, paragraphs, links


def _cut_to_words(paragraphs, limit):
    words_out, total = [], 0
    for para in paragraphs:
        w = para.split()
        if total + len(w) <= limit:
            words_out.append(para)
            total += len(w)
        else:
            remaining = limit - total
            if remaining > 15:
                part = " ".join(w[:remaining])
                cut = part.rfind(". ")
                part = part[:cut + 1] if cut > len(part) * 0.5 else part
                words_out.append(part)
                total += len(part.split())
            break
    return "\n".join(words_out), total


def crawl_documents(num_docs=NUM_DOCS, words_per_doc=WORDS_PER_DOC):
    os.makedirs(DOCS_DIR, exist_ok=True)
    for f in os.listdir(DOCS_DIR):
        if f.endswith(".txt"):
            os.remove(os.path.join(DOCS_DIR, f))

    docs = []
    for title_seed, slug in SEEDS:
        if len(docs) >= num_docs:
            break
        url = "https://en.wikipedia.org/wiki/" + title_seed.replace(" ", "_")
        print(f"-> {url}")
        html = _fetch(url)
        if not html:
            continue
        title, paragraphs, links = _parse_page(html)

        extra_used = 0
        if sum(len(p.split()) for p in paragraphs) < max(MIN_WORDS_PER_DOC, words_per_doc):
            for link in links[:15]:
                if sum(len(p.split()) for p in paragraphs) >= words_per_doc:
                    break
                time.sleep(0.4)
                h2 = _fetch(link, retries=1)
                if h2:
                    _, p2, _ = _parse_page(h2)
                    paragraphs.extend(p2[:6])
                    extra_used += 1

        text, n_words = _cut_to_words(paragraphs, words_per_doc)
        if n_words < MIN_WORDS_PER_DOC:
            continue

        idx = len(docs) + 1
        fname = f"{idx:02d}_{slug}.txt"
        with open(os.path.join(DOCS_DIR, fname), "w", encoding="utf-8") as fh:
            fh.write(text)
        docs.append({
            "id": idx - 1,
            "slug": slug,
            "title": title or title_seed,
            "url": url,
            "file": fname,
            "words": n_words,
            "text": text,
        })
        print(f"   saved {fname} ({n_words} words)")
        time.sleep(0.6)

    with open(DOCUMENTS_JSON, "w", encoding="utf-8") as fh:
        json.dump(docs, fh, ensure_ascii=False, indent=2)
    return docs


def load_documents():
    if not os.path.exists(DOCUMENTS_JSON):
        raise FileNotFoundError("documents.json not found - run: python main.py crawl")
    with open(DOCUMENTS_JSON, encoding="utf-8") as fh:
        return json.load(fh)