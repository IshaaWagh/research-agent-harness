"""Tools the research agent can call."""

import json
import re
from pathlib import Path
from typing import Any

SOURCES_PATH = Path(__file__).parent / "data" / "sources.json"
MAX_RESULTS = 3

PROVENANCE_NOTICE = (
    "These records were manually curated. Their URLs were not opened or "
    "verified during this search."
)

# Common words that would otherwise match unrelated titles.
_STOPWORDS = frozenset(
    "a about an and are by for from has in is it its of on or that the this to was what".split()
)


def _load_records() -> list[dict[str, Any]]:
    return json.loads(SOURCES_PATH.read_text(encoding="utf-8"))["records"]


def _words(text: str) -> set[str]:
    """Split text into lowercase words, ignoring punctuation and stopwords."""
    return set(re.findall(r"[a-z0-9]+", text.lower())) - _STOPWORDS


def search_sources(query: str) -> dict[str, Any]:
    """Search a small local collection of curated sources about curious facts.

    Use this when a task needs factual evidence or a source to cite. The
    collection is small and matches whole words, so use one to four specific
    topic words, such as "octopus" or "unsolved space mystery".

    Args:
        query: Topic words to look for.

    Returns:
        Up to three matching sources with evidence text and URLs, or a message
        saying that nothing matched.
    """
    query_words = _words(query)

    scored = []
    for record in _load_records():
        record_words = _words(" ".join([record["title"], *record["keywords"]]))
        score = len(query_words & record_words)
        if score:
            scored.append((score, record))

    if not scored:
        return {
            "status": "no_match",
            "message": f"No matching sources found for {query!r}.",
            "sources": [],
        }

    # Best match first. Python's sort keeps file order for equal scores.
    scored.sort(key=lambda item: item[0], reverse=True)
    return {
        "status": "ok",
        "provenance_notice": PROVENANCE_NOTICE,
        "sources": [
            {
                "title": record["title"],
                "evidence": record["evidence"],
                "source_title": record["source_title"],
                "source_url": record["source_url"],
            }
            for _, record in scored[:MAX_RESULTS]
        ],
    }
