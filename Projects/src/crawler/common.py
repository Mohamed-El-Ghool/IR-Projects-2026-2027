"""Shared helpers for all crawlers: polite HTTP, text cleaning, classification, schema."""
import hashlib
import logging
import re
import time
from datetime import datetime, timezone

import html
import unicodedata
from email.utils import parsedate_to_datetime

import dateparser
import requests
from bs4 import BeautifulSoup

log = logging.getLogger("crawler")

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; OpportunityHubBot/1.0; university IR student project)"}
DELAY = 1.5                    # seconds between requests (be polite)
NO_DEADLINE_TS = 9999999999    # value stored for opportunities with no deadline (open jobs)

_session = requests.Session()
_session.headers.update(HEADERS)


def fetch(url, params=None, as_json=False, retries=3):
    """GET request with retries and polite request delays."""

    for attempt in range(retries):
        try:
            response = _session.get(
                url,
                params=params,
                timeout=(10, 30)
            )

            time.sleep(DELAY)

            if response.status_code == 200:

                if as_json:
                    return response.json()

                if (
                    not response.encoding
                    or response.encoding.lower() == "iso-8859-1"
                ):
                    response.encoding = (
                        response.apparent_encoding or "utf-8"
                    )

                return response.text

            if response.status_code in (403, 404, 410):
                log.warning(
                    "HTTP %s for %s",
                    response.status_code,
                    response.url
                )
                return None

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")

                try:
                    wait = float(retry_after)
                except (TypeError, ValueError):
                    wait = 10 * (attempt + 1)

                time.sleep(min(max(wait, 1), 60))
                continue

            if response.status_code >= 500:
                log.warning(
                    "Server error %s for %s",
                    response.status_code,
                    response.url
                )

                time.sleep(3 * (attempt + 1))
                continue

            log.warning(
                "HTTP %s for %s",
                response.status_code,
                response.url
            )

        except (requests.RequestException, ValueError) as e:

            log.warning(
                "Request error for %s: %s",
                url,
                e
            )

            time.sleep(3 * (attempt + 1))

    return None

def clean_html(raw_html):

    if not raw_html:
        return ""

    source = html.unescape(str(raw_html))

    source = unicodedata.normalize("NFC", source)

    soup = BeautifulSoup(source, "html.parser")

    for tag in soup([
        "script",
        "style",
        "noscript",
        "template"
    ]):
        tag.decompose()

    text = soup.get_text("\n")

    text = html.unescape(text)

    text = unicodedata.normalize("NFC", text)

    text = re.sub(r"[ \t\xa0]+", " ", text)

    text = re.sub(r" *\n *", "\n", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def detect_language(text):
    letters = re.findall(r"[A-Za-z\u0600-\u06FF]", text or "")
    if not letters:
        return "en"
    arabic = sum(1 for c in letters if "\u0600" <= c <= "\u06FF")
    return "ar" if arabic / len(letters) > 0.3 else "en"


# ---------------------------------------------------------------- classification
FIELD_KEYWORDS = {
    "software engineering": r"software|developer|programmer|backend|back-end|frontend|front-end|full[- ]?stack|devops|"
                            r"mobile app|android|ios|web develop|python|java\b|javascript|react|node\.?js|qa engineer|"
                            r"مبرمج|برمجة|مطور",
    "data science & AI": r"data scien|data analy|machine learning|\bai\b|artificial intelligence|deep learning|"
                         r"\bnlp\b|big data|business intelligence|تحليل البيانات|ذكاء اصطناعي",
    "engineering": r"civil|mechanical|electrical|electronics|chemical engineer|construction|structural|"
                   r"engineer|هندس",
    "medicine & health": r"medical|medicine|nurs|doctor|physician|health|pharma|clinical|dental|hospital|"
                         r"public health|طب|تمريض|صيدل|صحة",
    "science & research": r"research|biolog|chemistry|physics|laborator|phd|postdoc|scientist|agricultur|"
                          r"environment|climate|أبحاث|علوم",
    "accounting & finance": r"account|finance|financial|audit|tax|bookkeep|banking|payroll|treasury|"
                            r"محاسب|مالية|تدقيق",
    "translation & languages": r"translat|interpret|localization|linguist|language teacher|proofread|"
                               r"ترجمة|مترجم",
    "marketing & sales": r"marketing|seo\b|sales|social media|brand|content (writer|creator)|copywrit|"
                         r"growth|تسويق|مبيعات",
    "design & media": r"designer|ux|ui\b|graphic|video edit|animation|photograph|creative|تصميم",
    "education & training": r"teacher|teaching|lecturer|tutor|education|instructor|trainer|تدريس|معلم",
    "law & policy": r"lawyer|legal|law\b|policy|paralegal|compliance|human rights|قانون|محام",
    "hr & admin": r"\bhr\b|human resources|recruit|talent|administrat|office manager|secretary|assistant",
    "customer support": r"customer (support|service|success)|support (agent|specialist)|call center|help ?desk",
    "business & management": r"manager|management|business|operations|project manage|product manager|"
                             r"entrepreneur|consultant|leadership|إدارة",
}
_FIELD_RE = {k: re.compile(v, re.I) for k, v in FIELD_KEYWORDS.items()}


def classify_field(title, extra=""):
    """Title matches weigh 3x more than body/tag matches."""
    best, best_score = "general", 0
    for field, rx in _FIELD_RE.items():
        score = 3 * len(rx.findall(title or "")) + len(rx.findall((extra or "")[:1500]))
        if score > best_score:
            best, best_score = field, score
    return best


def detect_type(title, tags="", default="job"):
    t = f"{title} {tags}".lower()
    if re.search(r"intern(ship)?\b|trainee|apprentice|تدريب|co-?op\b", t):
        return "internship"
    if re.search(r"scholarship|fellowship|grant\b|bursary|stipend|منحة|زمالة|funded (master|phd|study)", t):
        return "scholarship"
    if re.search(r"\bjobs?\b|vacanc|hiring|we are looking|وظيفة|وظائف", t):
        return "job"
    return default


def detect_level(title, text=""):
    t = f"{title} {(text or '')[:600]}".lower()
    if re.search(r"senior|\blead\b|principal|head of|director|manager|experienced|staff\b", t):
        return "experienced"
    if re.search(r"master|msc|\bphd\b|doctora|postgraduate|post-graduate|ماجستير|دكتوراه", t):
        return "postgraduate"
    if re.search(r"junior|entry[- ]level|fresh(er)?|new grad|graduate (program|scheme)|حديثي التخرج|خريج", t):
        return "fresh-grad"
    if re.search(r"intern|trainee|undergraduate|bachelor|student|طالب|بكالوريوس", t):
        return "undergraduate"
    return "any"


_COUNTRIES = ["Egypt", "Saudi Arabia", "UAE", "United Arab Emirates", "Qatar", "Jordan", "Morocco", "Tunisia",
              "Kenya", "Nigeria", "Ghana", "South Africa", "Germany", "France", "United Kingdom", "UK", "USA",
              "United States", "Canada", "Australia", "China", "Japan", "South Korea", "Turkey", "Hungary", "Italy",
              "Spain", "Netherlands", "Sweden", "Norway", "Finland", "Denmark", "Switzerland", "Austria", "Poland",
              "India", "Malaysia", "Singapore", "New Zealand", "Ireland", "Belgium", "Russia", "Brazil"]
_COUNTRY_RE = re.compile(r"\b(" + "|".join(re.escape(c) for c in _COUNTRIES) + r")\b")


def detect_country(title, text=""):
    m = _COUNTRY_RE.search(title or "") or _COUNTRY_RE.search((text or "")[:1200])
    return m.group(1) if m else "International"


_MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
_DATE = (rf"({_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS},?\s+\d{{4}}"
         r"|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})")
_DEADLINE_RE = re.compile(
    r"(?:deadline|closing date|closes?|apply (?:by|before)|last date(?: to apply)?|الموعد النهائي|آخر موعد)"
    r"[^0-9A-Za-z]{0,25}(?:is|on)?[^0-9A-Za-z]{0,10}" + _DATE, re.I)


def extract_deadline(text):
    """Return ISO date string (YYYY-MM-DD) or None."""
    m = _DEADLINE_RE.search(text or "")
    if not m:
        return None
    d = dateparser.parse(m.group(1), languages=["en", "ar"], settings={"PREFER_DATES_FROM": "future"})
    return d.strftime("%Y-%m-%d") if d else None


def _norm(s):
    return re.sub(r"[^a-z0-9\u0600-\u06FF]+", " ", (s or "").lower()).strip()


def make_id(title, org, url):
    key = f"{_norm(title)}|{_norm(org)}" if org else url
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def make_opportunity(
    *,
    title,
    url,
    source,
    description,
    organization="",
    otype=None,
    default_type="job",
    country=None,
    remote=False,
    level=None,
    field=None,
    deadline=None,
    tags=None,
    posted_at=None
):

    title = (title or "").strip()

    # Keep the complete description.
    # Chunking will be done later during RAG processing.
    description = (description or "").strip()

    organization = (organization or "").strip()

    url = (url or "").strip()

    # Normalize tags.
    if tags is None:
        tags = []

    elif isinstance(tags, str):
        tags = [tags]

    else:
        tags = [
            str(tag).strip()
            for tag in tags
            if tag is not None and str(tag).strip()
        ]

    tag_text = " ".join(tags)

    opportunity_type = (
        otype or detect_type(title, tag_text, default_type)
    )

    deadline = deadline or extract_deadline(description)

    deadline_ts = NO_DEADLINE_TS

    if deadline:

        try:

            deadline_date = datetime.strptime(
                deadline,
                "%Y-%m-%d"
            ).replace(tzinfo=timezone.utc)

            deadline_ts = int(deadline_date.timestamp())

        except (TypeError, ValueError):

            deadline = None

    return {

        "id": make_id(title, organization, url),

        "title": title,

        "type": opportunity_type,

        "organization": organization,

        "country": country or detect_country(
            title,
            description
        ),

        "remote": bool(remote),

        "level": level or detect_level(
            title,
            description
        ),

        "field": field or classify_field(
            title,
            tag_text + " " + description
        ),

        "deadline": deadline,

        "deadline_ts": deadline_ts,

        "language": detect_language(
            title + " " + description
        ),

        "description": description,

        "tags": tags,

        "url": url,

        "source": source,

        "posted_at": posted_at,

        "scraped_at": datetime.now(
            timezone.utc
        ).strftime("%Y-%m-%d")
    }
