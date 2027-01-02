"""Checks one proposed discovery against the text the agent's tools actually returned.

A proposal ends up in one of three states:

- verified: its quote was found in the text of a page the agent read.
- abstract_only: its quote was found in a paper's abstract, so it is what the study
  reports, not something checked in the paper itself.
- excerpt_only: its quote was found only in a short search excerpt, so it rests
  on a few sentences, not a page that was read.
- rejected: unknown source, quote not found, quote too short, or a duplicate. The
  `DiscoveryStore` keeps rejected proposals with the reason, so problems stay visible.

Quotes are compared after light normalization (case, whitespace, curly quotes,
dashes, markdown symbols), never by meaning: a paraphrase is not evidence.
"""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from questbunny_harness.schemas import ClaimCheckStatus, Discovery, EvidenceStatus

if TYPE_CHECKING:
    from questbunny_harness.trail import Source

MIN_QUOTE_WORDS = 6  # shorter quotes are too easy to find by chance
CONTEXT_CHARS = 500  # source text shown on each side of a quote in the claim check
SIMILAR_CLAIM_RATIO = 0.9  # claims this alike count as the same discovery

_TRANSLATE = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "`": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u2026": "...",
    "#": " ", "*": " ", "|": " ", "\\": " ",
})
_ELLIPSIS = re.compile(r"\s*(?:\[\s*\.\.\.\s*\]|\.{3,})\s*")
_SPACES = re.compile(r"\s+")


@dataclass
class CheckedDiscovery:
    """An accepted discovery, with the ID the application gave it."""

    id: str
    discovery: Discovery
    status: EvidenceStatus
    url: str
    title: str
    claim_check: ClaimCheckStatus = "unchecked"
    claim_problem: str = ""  # what the model found wrong with the wording
    original: Discovery | None = None  # as first recorded, once the wording was corrected


@dataclass
class RejectedDiscovery:
    discovery: Discovery
    reason: str


@dataclass
class Assessment:
    """The outcome of checking one proposal. Exactly one of `status` and `reason` is set."""

    status: EvidenceStatus | None = None
    reason: str | None = None
    duplicate_of: CheckedDiscovery | None = None  # set when the reason is a duplicate


def assess(discovery: Discovery, source: "Source | None", accepted: Sequence[CheckedDiscovery]) -> Assessment:
    """Check a proposal against its source and against discoveries already accepted."""
    reason = _problem(discovery, source)
    if reason is not None:
        return Assessment(reason=reason)
    found = _duplicate_of(discovery, accepted)
    if found is not None:
        reason, earlier = found
        return Assessment(reason=reason, duplicate_of=earlier)
    assert source is not None
    return Assessment(status=evidence_status(discovery, source))


def evidence_status(discovery: Discovery, source: "Source") -> EvidenceStatus:
    """Where the quote was found, strongest first: a page that was read, an abstract, an excerpt."""
    if quote_in(discovery.evidence_quote, source.page_text):
        return "verified"
    return "abstract_only" if quote_in(discovery.evidence_quote, source.abstract) else "excerpt_only"


def quote_in(quote: str, text: str) -> bool:
    """True if every part of the quote appears in the text, in order.

    Parts are separated by an ellipsis ("..." or "[...]") in the quote.
    """
    if not text:
        return False
    haystack = normalize(text)
    position = 0
    for part in quote_parts(quote):
        found = haystack.find(part, position)
        if found < 0:
            return False
        position = found + len(part)
    return True


def quote_context(quote: str, source: "Source") -> str:
    """The source's own text around each part of a quote, to compare a claim with.

    Parts far apart give separate passages, joined with "[...]".
    """
    text = next(t for t in (source.page_text, source.abstract, *source.excerpts) if quote_in(quote, t))
    haystack, positions = _normalize_with_positions(text)
    spans: list[list[int]] = []
    position = 0
    for part in quote_parts(quote):
        found = haystack.find(part, position)
        if found < 0:  # rare: characters that only normalize as a group
            return text[: 2 * CONTEXT_CHARS + len(quote)]
        position = found + len(part)
        start = max(0, positions[found] - CONTEXT_CHARS)
        end = min(len(text), positions[position - 1] + 1 + CONTEXT_CHARS)
        # Whole words only.
        while start > 0 and not text[start - 1].isspace():
            start -= 1
        while end < len(text) and not text[end].isspace():
            end += 1
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    return " [...] ".join(text[start:end].strip() for start, end in spans)


def _normalize_with_positions(text: str) -> tuple[str, list[int]]:
    """Like `normalize`, plus where in `text` each normalized character came from."""
    characters: list[str] = []
    positions: list[int] = []
    for index, original in enumerate(text):
        for character in unicodedata.normalize("NFKC", original).translate(_TRANSLATE).casefold():
            if character.isspace():
                if not characters or characters[-1] == " ":
                    continue
                character = " "
            characters.append(character)
            positions.append(index)
    return "".join(characters), positions


def quote_parts(quote: str) -> list[str]:
    """The normalized pieces of a quote between ellipses."""
    spaced = _ELLIPSIS.sub(" \0 ", quote.translate(_TRANSLATE))
    parts = (normalize(part).strip(" \"'") for part in spaced.split("\0"))
    return [part for part in parts if part]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    return _SPACES.sub(" ", text).strip().casefold()


def _problem(discovery: Discovery, source: "Source | None") -> str | None:
    if source is None:
        return f"Source {discovery.source_id!r} did not come from any search result or page read in this run."
    parts = quote_parts(discovery.evidence_quote)
    if sum(len(part.split()) for part in parts) < MIN_QUOTE_WORDS:
        return f"The quote is shorter than {MIN_QUOTE_WORDS} words, too short to show where it came from."
    texts = [source.page_text, source.abstract, *source.excerpts]
    if not any(quote_in(discovery.evidence_quote, text) for text in texts):
        short = "its abstract" if source.abstract else "its search excerpts"
        where = f"the page that was read or {short}" if source.was_read else short
        return f"The quote was not found in {where} for {source.source_id}."
    return None


def _duplicate_of(
    discovery: Discovery, accepted: Sequence[CheckedDiscovery]
) -> tuple[str, CheckedDiscovery] | None:
    quote = normalize(discovery.evidence_quote)
    claim = normalize(discovery.claim)
    for earlier in accepted:
        same_source = earlier.discovery.source_id.strip() == discovery.source_id.strip()
        earlier_quote = normalize(earlier.discovery.evidence_quote)
        if same_source and (quote in earlier_quote or earlier_quote in quote):
            return f"Duplicate of {earlier.discovery.headline!r}: it uses the same quote.", earlier
        if SequenceMatcher(None, claim, normalize(earlier.discovery.claim)).ratio() >= SIMILAR_CLAIM_RATIO:
            return f"Duplicate of {earlier.discovery.headline!r}: it makes the same claim.", earlier
    return None
