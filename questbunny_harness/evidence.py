"""Checks the agent's discoveries against the text its tools actually returned.

Each discovery ends up in one of three groups:

- verified: its quote was found in the text of a page the agent read.
- excerpt_only: its quote was found only in a short search excerpt, so it rests
  on a few sentences, not a page that was read.
- rejected: unknown source, quote not found, or a duplicate. Rejected
  discoveries are kept with a reason, so problems stay visible.

Quotes are compared after light normalization (case, whitespace, curly quotes,
dashes, markdown symbols), never by meaning: a paraphrase is not evidence.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Literal

from questbunny_harness.schemas import Discovery, ResearchReport
from questbunny_harness.trail import ResearchTrail, Source

MIN_QUOTE_WORDS = 6  # shorter quotes are too easy to find by chance
SIMILAR_CLAIM_RATIO = 0.9  # claims this alike count as the same discovery

Status = Literal["verified", "excerpt_only"]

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
    discovery: Discovery
    status: Status
    url: str
    title: str


@dataclass
class RejectedDiscovery:
    discovery: Discovery
    reason: str


@dataclass
class ReviewedReport:
    summary: str
    accepted: list[CheckedDiscovery] = field(default_factory=list)
    rejected: list[RejectedDiscovery] = field(default_factory=list)

    @property
    def verified(self) -> list[CheckedDiscovery]:
        return [item for item in self.accepted if item.status == "verified"]

    @property
    def excerpt_only(self) -> list[CheckedDiscovery]:
        return [item for item in self.accepted if item.status == "excerpt_only"]


def check_report(report: ResearchReport, trail: ResearchTrail) -> ReviewedReport:
    """Sort each discovery into verified, excerpt_only or rejected."""
    reviewed = ReviewedReport(summary=report.summary)
    for discovery in report.discoveries:
        source = trail.sources.get(discovery.source_id.strip())
        reason = _problem(discovery, source)
        if reason is None:
            reason = _duplicate_of(discovery, reviewed.accepted)
        if reason is not None:
            reviewed.rejected.append(RejectedDiscovery(discovery, reason))
            continue
        assert source is not None
        status: Status = "verified" if quote_in(discovery.evidence_quote, source.page_text) else "excerpt_only"
        reviewed.accepted.append(CheckedDiscovery(discovery, status, source.url, source.title))
    return reviewed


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


def quote_parts(quote: str) -> list[str]:
    """The normalized pieces of a quote between ellipses."""
    spaced = _ELLIPSIS.sub(" \0 ", quote.translate(_TRANSLATE))
    parts = (normalize(part).strip(" \"'") for part in spaced.split("\0"))
    return [part for part in parts if part]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    return _SPACES.sub(" ", text).strip().casefold()


def _problem(discovery: Discovery, source: Source | None) -> str | None:
    if source is None:
        return f"Source {discovery.source_id!r} did not come from any search result or page read in this run."
    parts = quote_parts(discovery.evidence_quote)
    if sum(len(part.split()) for part in parts) < MIN_QUOTE_WORDS:
        return f"The quote is shorter than {MIN_QUOTE_WORDS} words, too short to show where it came from."
    texts = [source.page_text, *source.excerpts]
    if not any(quote_in(discovery.evidence_quote, text) for text in texts):
        where = "the page that was read or its search excerpts" if source.was_read else "its search excerpts"
        return f"The quote was not found in {where} for {source.source_id}."
    return None


def _duplicate_of(discovery: Discovery, accepted: list[CheckedDiscovery]) -> str | None:
    quote = normalize(discovery.evidence_quote)
    claim = normalize(discovery.claim)
    for earlier in accepted:
        same_source = earlier.discovery.source_id.strip() == discovery.source_id.strip()
        earlier_quote = normalize(earlier.discovery.evidence_quote)
        if same_source and (quote in earlier_quote or earlier_quote in quote):
            return f"Duplicate of {earlier.discovery.headline!r}: it uses the same quote."
        if SequenceMatcher(None, claim, normalize(earlier.discovery.claim)).ratio() >= SIMILAR_CLAIM_RATIO:
            return f"Duplicate of {earlier.discovery.headline!r}: it makes the same claim."
    return None
