"""
One function per source. Each returns list[dict] (project schema).
Public JSON APIs / RSS feeds are used instead of HTML scraping: more stable, allowed, and faster.
"""
import logging

import feedparser

from crawler.common import clean_html, fetch, make_opportunity

log = logging.getLogger("crawler")


# =============================================================== JOBS (APIs)
def remotive():
    data = fetch("https://remotive.com/api/remote-jobs", as_json=True) or {}
    out = []
    for j in data.get("jobs", []):
        out.append(make_opportunity(
            title=j.get("title"), url=j.get("url"), source="remotive", organization=j.get("company_name", ""),
            description=clean_html(j.get("description")), otype="internship" if "intern" in (j.get("job_type") or "") else "job",
            country=j.get("candidate_required_location") or "Worldwide", remote=True,
            tags=[j.get("category", "")] + (j.get("tags") or []), posted_at=j.get("publication_date")))
    return out


def remoteok():
    data = fetch("https://remoteok.com/api", as_json=True) or []
    out = []
    for j in data:
        if not isinstance(j, dict) or "position" not in j:   # first element is a legal notice
            continue
        out.append(make_opportunity(
            title=j.get("position"), url=j.get("url"), source="remoteok", organization=j.get("company", ""),
            description=clean_html(j.get("description")), country=j.get("location") or "Worldwide",
            remote=True, tags=j.get("tags") or [], posted_at=j.get("date")))
    return out


def arbeitnow(max_pages=8):
    """Many on-site jobs (mostly Europe) + remote ones."""
    out = []
    for page in range(1, max_pages + 1):
        data = fetch("https://www.arbeitnow.com/api/job-board-api", params={"page": page}, as_json=True)
        if not data or not data.get("data"):
            break
        for j in data["data"]:
            types = " ".join(j.get("job_types") or [])
            out.append(make_opportunity(
                title=j.get("title"), url=j.get("url"), source="arbeitnow", organization=j.get("company_name", ""),
                description=clean_html(j.get("description")), country=j.get("location") or "Germany",
                remote=bool(j.get("remote")), tags=(j.get("tags") or []) + [types],
                posted_at=str(j.get("created_at", ""))))
    return out


def jobicy():
    data = fetch("https://jobicy.com/api/v2/remote-jobs", params={"count": 100}, as_json=True) or {}
    out = []
    for j in data.get("jobs", []):
        ind = j.get("jobIndustry") or []
        jt = j.get("jobType") or []
        out.append(make_opportunity(
            title=j.get("jobTitle"), url=j.get("url"), source="jobicy", organization=j.get("companyName", ""),
            description=clean_html(j.get("jobDescription") or j.get("jobExcerpt")),
            country=j.get("jobGeo") or "Worldwide", remote=True,
            tags=(ind if isinstance(ind, list) else [ind]) + (jt if isinstance(jt, list) else [jt]),
            posted_at=j.get("pubDate")))
    return out


def himalayas(max_pages=15, page_size=20):
    out = []
    for p in range(max_pages):
        data = fetch("https://himalayas.app/jobs/api", params={"limit": page_size, "offset": p * page_size}, as_json=True)
        if not data or not data.get("jobs"):
            break
        for j in data["jobs"]:
            locs = j.get("locationRestrictions") or []
            out.append(make_opportunity(
                title=j.get("title"), url=j.get("applicationLink") or j.get("guid"), source="himalayas",
                organization=j.get("companyName", ""), description=clean_html(j.get("description") or j.get("excerpt")),
                country=", ".join(locs) if locs else "Worldwide", remote=True,
                tags=(j.get("categories") or []) + [str(j.get("employmentType") or "")],
                posted_at=str(j.get("pubDate", ""))))
    return out


WWR_FEEDS = ["remote-jobs", "categories/remote-programming-jobs", "categories/remote-design-jobs",
             "categories/remote-customer-support-jobs", "categories/remote-sales-and-marketing-jobs",
             "categories/remote-management-and-finance-jobs", "categories/remote-product-jobs",
             "categories/remote-devops-sysadmin-jobs", "categories/all-other-remote-jobs"]


def weworkremotely():
    out = []
    for path in WWR_FEEDS:
        text = fetch(f"https://weworkremotely.com/{path}.rss")
        if not text:
            continue
        for e in feedparser.parse(text).entries:
            title = e.get("title", "")
            org = ""
            if ":" in title:                                  # "Company: Job title"
                org, title = [s.strip() for s in title.split(":", 1)]
            out.append(make_opportunity(
                title=title, url=e.get("link"), source="weworkremotely", organization=org,
                description=clean_html(e.get("summary")), country=e.get("region") or "Worldwide", remote=True,
                tags=[t.get("term", "") for t in e.get("tags", [])], posted_at=e.get("published")))
    return out


# ================================================ SCHOLARSHIPS / INTERNSHIPS (WordPress RSS)
# Any WordPress site exposes /feed/?paged=N, so one generic function covers all of them.
# Add or remove sites here; a broken feed is simply skipped.
WP_FEEDS = [
    # (source name, feed url, default type, max pages, remote)
    ("opportunitydesk", "https://opportunitydesk.org/feed/", "scholarship", 25, False),
    ("scholars4dev", "https://www.scholars4dev.com/feed/", "scholarship", 25, False),
    ("opportunitiesforafricans", "https://www.opportunitiesforafricans.com/feed/", "scholarship", 25, False),
    ("afterschoolafrica", "https://www.afterschoolafrica.com/feed/", "scholarship", 25, False),
    ("youthop", "https://youthop.com/feed", "scholarship", 25, False),
]


def wordpress_feed(source, feed_url, default_type, max_pages, remote):
    out, seen_first = [], None
    for page in range(1, max_pages + 1):
        url = feed_url if page == 1 else f"{feed_url.rstrip('/')}/?paged={page}"
        text = fetch(url)
        if not text:
            break
        entries = feedparser.parse(text).entries
        if not entries or entries[0].get("link") == seen_first:   # empty or repeated page -> stop
            break
        seen_first = entries[0].get("link")
        for e in entries:
            html = e["content"][0]["value"] if e.get("content") else e.get("summary", "")
            tags = [t.get("term", "") for t in e.get("tags", [])]
            out.append(make_opportunity(
                title=e.get("title"), url=e.get("link"), source=source, description=clean_html(html),
                default_type=default_type, remote=remote, tags=tags, posted_at=e.get("published")))
    return out


def all_wordpress_sources():
    return [(name, (lambda a=args: wordpress_feed(*a))) for name, *rest in WP_FEEDS
            for args in [(name, *rest)]]


# ------------------------------------------------------------------ registry
def get_sources():
    jobs = [("remotive", remotive), ("remoteok", remoteok), ("arbeitnow", arbeitnow), ("jobicy", jobicy),
            ("himalayas", himalayas), ("weworkremotely", weworkremotely)]
    return jobs + all_wordpress_sources()
