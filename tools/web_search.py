"""Tool 2: web search.

Anti-hallucination design: the LLM NEVER writes URLs. It only proposes search
queries and later selects/justifies results *by index* from what the search
engine actually returned. Every kept URL is additionally checked to be
reachable (HTTP status < 400).

Providers (tried in order, configurable with SEARCH_PROVIDERS):
  tavily     - needs TAVILY_API_KEY (free tier), best quality
  ddg        - DuckDuckGo via the `ddgs` package, no key
  arxiv      - arXiv API, no key: original papers (queried in addition to the web provider)
  wikipedia  - Wikipedia OpenSearch API, no key, always-on fallback
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from urllib.parse import urlparse

import httpx

TIMEOUT = float(os.getenv("SEARCH_TIMEOUT", "12"))
UA = {"User-Agent": "AUA-NLP-TeachingBot/1.0 (educational project)"}


class WebSearchError(RuntimeError):
    pass


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    provider: str
    query: str = ""

    def to_dict(self):
        return asdict(self)


# ----------------------------------------------------------- providers
def _tavily(query: str, n: int) -> list[SearchResult]:
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise WebSearchError("TAVILY_API_KEY not set")
    r = httpx.post("https://api.tavily.com/search", timeout=TIMEOUT,
                   json={"api_key": key, "query": query, "max_results": n})
    r.raise_for_status()
    return [SearchResult(x.get("title", ""), x["url"], x.get("content", "")[:300], "tavily", query)
            for x in r.json().get("results", []) if x.get("url")]


def _ddg(query: str, n: int) -> list[SearchResult]:
    from ddgs import DDGS

    rows = DDGS(timeout=int(TIMEOUT)).text(query, max_results=n)
    return [SearchResult(x.get("title", ""), x["href"], (x.get("body") or "")[:300], "ddg", query)
            for x in rows if x.get("href")]


def _wikipedia(query: str, n: int) -> list[SearchResult]:
    r = httpx.get("https://en.wikipedia.org/w/api.php", timeout=TIMEOUT, headers=UA, params={
        "action": "query", "list": "search", "srsearch": query, "srlimit": n,
        "format": "json", "utf8": 1})
    r.raise_for_status()
    out = []
    for x in r.json().get("query", {}).get("search", []):
        title = x["title"]
        snippet = (x.get("snippet") or "").replace('<span class="searchmatch">', "").replace("</span>", "")
        out.append(SearchResult(title, "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                                snippet[:300], "wikipedia", query))
    return out


def _paper_terms(query: str, limit: int = 4) -> list[str]:
    """arXiv ANDs every term, so drop filler words and keep the query short enough to match something."""
    filler = {"tutorial", "explained", "documentation", "demo", "demos", "interactive", "video", "lecture", "notes"}
    words = [w for w in dict.fromkeys(query.split()) if w.lower() not in filler]
    return (words or query.split())[:limit]


def _arxiv(query: str, n: int) -> list[SearchResult]:
    """arXiv API (no key): original papers, good for NLP/ML lectures."""
    import xml.etree.ElementTree as ET

    r = httpx.get("https://export.arxiv.org/api/query", timeout=TIMEOUT, headers=UA, follow_redirects=True,
                  params={"search_query": " AND ".join(f"all:{w}" for w in _paper_terms(query)),
                          "max_results": n, "sortBy": "relevance"})
    r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(r.text).findall("a:entry", ns):
        url = (e.findtext("a:id", "", ns) or "").replace("http://", "https://")
        url = url.rsplit("v", 1)[0] if url.rsplit("v", 1)[-1].isdigit() else url  # drop version suffix
        title = " ".join((e.findtext("a:title", "", ns) or "").split())
        summary = " ".join((e.findtext("a:summary", "", ns) or "").split())
        if url:
            out.append(SearchResult(f"{title} (arXiv paper)", url, summary[:300], "arxiv", query))
    return out


PROVIDERS = {"tavily": _tavily, "ddg": _ddg, "arxiv": _arxiv, "wikipedia": _wikipedia}
PAPER_PROVIDER = "arxiv"


def _provider_order() -> list[str]:
    raw = os.getenv("SEARCH_PROVIDERS", "tavily,ddg,arxiv,wikipedia")
    return [p.strip() for p in raw.split(",") if p.strip() in PROVIDERS]


# ------------------------------------------------------------- helpers
LOW_QUALITY = ("pinterest.", "facebook.com", "instagram.com", "tiktok.com", "quora.com")


def is_reachable(url: str) -> bool:
    try:
        with httpx.Client(timeout=TIMEOUT, headers=UA, follow_redirects=True) as c:
            r = c.head(url)
            if r.status_code in (403, 405) or r.status_code >= 400:
                r = c.get(url)  # many sites reject HEAD
            return r.status_code < 400
    except Exception:
        return False


def search(query: str, n: int = 5, errors: list[str] | None = None) -> list[SearchResult]:
    """Try the general web providers in order; return the first non-empty result list."""
    errors = errors if errors is not None else []
    for name in _provider_order():
        if name == PAPER_PROVIDER:
            continue
        try:
            res = PROVIDERS[name](query, n)
            if res:
                return res
        except Exception as e:
            errors.append(f"{name}: {e.__class__.__name__}: {str(e)[:120]}")
    return []


def relevance(r: SearchResult, keywords: set[str]) -> int:
    """How many distinct lecture keywords appear in the result's title + snippet."""
    from tools.slides import tokenize

    return len(set(tokenize(f"{r.title} {r.snippet}")) & keywords)


def multi_search(queries: list[str], per_query: int = 5, verify: bool = True,
                 max_total: int = 15, keywords: set[str] | None = None,
                 min_relevance: int = 2) -> tuple[list[SearchResult], list[str]]:
    """Run several queries (web + papers), de-duplicate, drop junk, off-topic and dead links.

    keywords: vocabulary of the lecture (from the slides). Results sharing fewer than
    `min_relevance` keywords with the lecture are dropped as off-topic (e.g. a TV show that
    happens to match an ambiguous query).
    Returns (results, errors). Raises WebSearchError only if *nothing* was found.
    """
    errors: list[str] = []
    seen, out = set(), []
    use_papers = PAPER_PROVIDER in _provider_order()
    for q in queries:
        found = search(q, per_query, errors)
        if use_papers:
            try:
                found += _arxiv(q, 2)
            except Exception as e:
                errors.append(f"arxiv: {e.__class__.__name__}")
        for r in found:
            # some engines merge several result titles into one ("A ...B ...C"): keep the first
            if r.title.count("...") > 1 or len(r.title) > 110:
                r.title = r.title.split("...")[0].strip()[:110] + "…"
            p = urlparse(r.url)
            key = (p.netloc.lower().removeprefix("www."), p.path.rstrip("/"))
            if p.scheme not in ("http", "https") or key in seen:
                continue
            if any(bad in p.netloc for bad in LOW_QUALITY):
                continue
            if keywords and relevance(r, keywords) < min_relevance:
                errors.append(f"dropped off-topic result: {r.title[:60]}")
                continue
            seen.add(key)
            out.append(r)
            if len(out) >= max_total:
                break
    if verify:
        alive = []
        for r in out:
            if is_reachable(r.url):
                alive.append(r)
            else:
                errors.append(f"dropped unreachable URL {r.url}")
        out = alive
    if not out:
        raise WebSearchError("Web search returned no usable results. " + "; ".join(errors[-3:]))
    return out, errors
