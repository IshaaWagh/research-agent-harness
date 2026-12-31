"""Scholarly search: papers and their abstracts from OpenAlex (openalex.org, CC0 data).

Only abstracts are used, never PDFs. An abstract says what a study reports, so it is
kept apart from pages that were read and from short search excerpts.

A key is optional. Without one, OpenAlex gives each network a small free daily budget
(about 100 searches when this was written).
"""

import os
import re
from typing import Any
from urllib.parse import urlsplit

from questbunny_harness.web_search import (
    UNTRUSTED_NOTICE,
    ProviderError,
    _request,
    normalize_domain,
    source_id_for,
)

OPENALEX_URL = "https://api.openalex.org/works"
RESULTS = 5
MAX_ABSTRACT_CHARS = 2500
MIN_ABSTRACT_WORDS = 20  # shorter "abstracts" are usually stray text
FIELDS = (
    "id,doi,display_name,publication_year,type,cited_by_count,"
    "abstract_inverted_index,primary_location,best_oa_location,authorships"
)
ONLY_USABLE = "has_abstract:true,is_retracted:false"
LOOSE_NOTE = (
    "No title or abstract contains all the query's words, so these are loose full-text matches and may be "
    "off-topic. Fewer, more specific words work better."
)
# These have a meaning in OpenAlex filters, so they cannot be part of a query.
_FILTER_SYNTAX = re.compile(r"[,:|!\"()<>*?~&\\]+")


def search_scholarly(query: str) -> dict[str, Any]:
    """Search papers by topic and return their abstracts.

    Titles and abstracts are searched first. Only if nothing matches is the full
    text searched, which finds more but is much less precise.
    """
    query = " ".join(_FILTER_SYNTAX.sub(" ", query).split())
    if not query:
        return _error("The query is empty.")

    notes: list[str] = []
    try:
        results = _search({"filter": f"title_and_abstract.search:{query},{ONLY_USABLE}"})
        if not results:
            results = _search({"search": query, "filter": ONLY_USABLE})
            if results:
                notes.append(LOOSE_NOTE)
    except ProviderError as error:
        hint = " The free daily budget may be used up." if "HTTP 429" in str(error) else ""
        return _error(f"OpenAlex: {error}{hint}")

    return {
        "status": "ok" if results else "no_match",
        "query": query,
        "notice": UNTRUSTED_NOTICE,
        "provider_notes": notes,
        "results": results,
    }


def _search(params: dict[str, Any]) -> list[dict[str, Any]]:
    key = os.environ.get("OPENALEX_API_KEY", "").strip()
    params = {**params, "per-page": RESULTS, "select": FIELDS}
    if key:
        params["api_key"] = key
    data = _request("GET", OPENALEX_URL, key, params=params)
    found = (_result(work) for work in data.get("results") or [])
    return list({item["source_id"]: item for item in found if item}.values())


def _result(work: dict[str, Any]) -> dict[str, Any] | None:
    """One paper, or None if it has no usable abstract or web address."""
    abstract = abstract_text(work.get("abstract_inverted_index"))
    primary = work.get("primary_location") or {}
    url = str(work.get("doi") or primary.get("landing_page_url") or work.get("id") or "")
    if not _is_web(url) or len(abstract.split()) < MIN_ABSTRACT_WORDS:
        return None
    if len(abstract) > MAX_ABSTRACT_CHARS:
        abstract = abstract[:MAX_ABSTRACT_CHARS] + " ..."

    result = {
        "source_id": source_id_for(url),
        "title": " ".join(str(work.get("display_name") or "").split()) or "(untitled)",
        "url": url,
        "domain": normalize_domain(urlsplit(url).hostname or "") or "",
        "abstract": abstract,
        "citation": _citation(work, (primary.get("source") or {}).get("display_name")),
        "type": work.get("type") or "",
        "cited_by_count": work.get("cited_by_count") or 0,
        "found_by": ["openalex"],
    }
    open_url = str((work.get("best_oa_location") or {}).get("landing_page_url") or "")
    # read_page cannot read PDFs, so those are not offered.
    if _is_web(open_url) and not urlsplit(open_url).path.lower().endswith(".pdf") and open_url != url:
        result["open_access_url"] = open_url
    return result


def abstract_text(inverted: dict[str, list[int]] | None) -> str:
    """Rebuild an abstract. OpenAlex stores it as each word with its positions."""
    placed = sorted((position, word) for word, positions in (inverted or {}).items() for position in positions)
    return " ".join(" ".join(word for _, word in placed).split())


def _citation(work: dict[str, Any], published_in: str | None) -> str:
    """Such as 'A. Lee, B. Roy et al. (1988), Environmental Research'."""
    authors = [(entry.get("author") or {}).get("display_name") for entry in work.get("authorships") or []]
    authors = [name for name in authors if name]
    who = ", ".join(authors[:2]) + (" et al." if len(authors) > 2 else "")
    year = f"({work['publication_year']})" if work.get("publication_year") else ""
    return ", ".join(part for part in (" ".join(p for p in (who, year) if p), published_in) if part)


def _is_web(url: str) -> bool:
    return url.lower().startswith(("http://", "https://"))


def _error(message: str) -> dict[str, Any]:
    return {"status": "error", "message": message, "provider_notes": [], "results": []}
