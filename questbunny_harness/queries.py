"""Deterministic checks on the model's search queries.

Two jobs, both about not wasting searches on guesses:

- `similar`: is a query essentially one already run? Such a search is refused
  without using the budget.
- `unseen_terms`: which specific terms in a query (names, numbers) never appeared in
  anything the run has seen? This does not block the search. It shows in the trail,
  so a query built on the model's own assumptions is visible.
"""

import re
from collections.abc import Iterable

SIMILARITY = 0.8  # word-set overlap at or above this counts as the same query

_STOPWORDS = frozenset(
    "a an the of in on at to for and or with by from about what how why is are was were it its as".split()
)
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]*")


def words(text: str) -> set[str]:
    """Lowercase words of a query, without filler words."""
    return {word for word in (w.lower() for w in _WORD.findall(text)) if word not in _STOPWORDS}


def similar(first: str, second: str) -> bool:
    """True if two queries use (nearly) the same words, whatever their order."""
    a, b = words(first), words(second)
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= SIMILARITY


def unseen_terms(query: str, seen_texts: Iterable[str]) -> list[str]:
    """Specific terms in the query that appear in none of the texts the run has seen.

    A term is specific if it is capitalized (three or more letters) or a number
    of three or more digits, such as a year.
    """
    candidates = {
        token.lower()
        for token in _WORD.findall(query)
        if (token[0].isupper() and len(token) >= 3) or (token.isdigit() and len(token) >= 3)
    } - _STOPWORDS
    if not candidates:
        return []
    seen: set[str] = set()
    for text in seen_texts:
        seen.update(word.lower() for word in _WORD.findall(text))
        if candidates <= seen:
            return []
    return sorted(candidates - seen)
