"""Schemas for the research engine.

There are two kinds of models here:

- Proposals the model makes through tools: `Plan` (record_plan), `Discovery` (record_discovery) and
  the outline pieces (finish). Their field descriptions are sent to the model as
  part of each tool's schema, so they are written as instructions to it.
- The result the application builds and owns: `ResearchResult`. Discoveries in it
  are the application's stored, checked copies, and the outline refers to them
  by ID, so the model can never change evidence through the outline.

Python code and the model's tool inputs use snake_case. Serialized output
(`model_dump(by_alias=True)`) uses the camelCase names of the external contract.
"""

from typing import Literal

from pydantic import AliasGenerator, BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel

DiscoveryKind = Literal[
    "unusual_phenomenon",
    "surprising_connection",
    "niche_detail",
    "fascinating_story",
    "unanswered_question",
]

# Editorial possibilities, not templates.
SectionStructure = Literal[
    "explanation",
    "story",
    "artifact",
    "investigation",
    "comparison",
    "debate",
    "demonstration",
    "connection",
    "collection",
    "open_question",
]

# verified: quoted from a page that was read. abstract_only: from a paper's abstract, so
# it is what the study reports, not a checked paper. excerpt_only: from a search excerpt.
EvidenceStatus = Literal["verified", "abstract_only", "excerpt_only"]

# The model's own comparison of a discovery's wording with its source (claims.py).
# unchecked: not compared. kept: compared and left as it was. corrected: reworded.
# flagged: a problem was named but not fixed.
ClaimCheckStatus = Literal["unchecked", "kept", "corrected", "flagged"]

# complete: validated outline. degraded: the outline still failed validation after
# the allowed corrections. insufficient_evidence: not enough supported material
# for a narrative. partial: the run ended before the model finished.
ResultStatus = Literal["complete", "degraded", "insufficient_evidence", "partial"]

NO_CAVEAT = frozenset({"", "none", "no", "n/a", "na", "null", "nil", "-", "no caveat", "no caveats", "none known"})

MAX_DISCOVERIES = 6
MIN_DISCOVERIES_FOR_NARRATIVE = 2
MAX_SECTIONS = 6
MAX_ENRICHMENT_LEADS = 4
MIN_DIRECTIONS, MAX_DIRECTIONS = 2, 4  # usually 3; the limits of the product experience, section 6.3
MAX_CORRECTIONS = 2  # after a failed finish, the model may correct this many times


class ContractModel(BaseModel):
    """Validates with snake_case names, serializes with camelCase aliases."""

    model_config = ConfigDict(alias_generator=AliasGenerator(serialization_alias=to_camel))


def _without_empty_words(value: str) -> str:
    value = value.strip()
    return "" if value.rstrip(".").strip().lower() in NO_CAVEAT else value


# --- What the model proposes ---


class Discovery(ContractModel):
    """One evidence-backed finding, proposed by the model."""

    headline: str = Field(
        min_length=3,
        max_length=150,
        description=(
            "A short, intriguing headline for the discovery, at most 150 characters. It must be as true "
            "to the source as the claim."
        ),
    )
    claim: str = Field(
        min_length=10,
        max_length=600,
        description=(
            "What the source says, in your own words, at most 600 characters. Claim no more than the quote "
            "supports: keep the source's own limits (some, about, may, one account) and add no detail, "
            "number or cause it does not give."
        ),
    )
    why_interesting: str = Field(
        min_length=10,
        max_length=400,
        description=(
            "Why a curious reader would find this surprising or worth exploring, at most 400 characters. "
            "This is your interpretation, so do not add facts here."
        ),
    )
    kind: DiscoveryKind = Field(description="The kind of discovery.")
    source_id: str = Field(
        description="The source ID of the result or page the quote comes from, such as W1a2b3c.",
    )
    evidence_quote: str = Field(
        min_length=20,
        max_length=600,
        description=(
            "Words copied exactly from that source's text as a tool returned it, "
            "supporting the claim. At most 600 characters: one to three sentences are enough. "
            "Use ... between parts if you skip words."
        ),
    )
    caveat: str = Field(
        default="",
        max_length=300,
        description=(
            "Optional. Any doubt, limit or disagreement a reader should know about this claim. "
            "Leave it empty if there is none."
        ),
    )

    @field_validator("caveat")
    @classmethod
    def _no_empty_caveats(cls, value: str) -> str:
        """Models sometimes write "None" instead of leaving this empty; that is not a caveat."""
        return _without_empty_words(value)


class ClaimCheck(ContractModel):
    """The model's verdict on one discovery's wording, given when the application asks for it."""

    discovery_id: str = Field(description="The discovery that was checked, such as D1.")
    problem: str = Field(
        default="",
        max_length=400,
        description="What in its wording goes beyond the source text. Leave it empty if nothing does.",
    )
    headline: str = Field(default="", max_length=150, description="The corrected headline. Empty keeps it.")
    claim: str = Field(default="", max_length=600, description="The corrected claim. Empty keeps it.")
    why_interesting: str = Field(default="", max_length=400, description="The corrected text. Empty keeps it.")
    caveat: str = Field(
        default="",
        max_length=300,
        description="A doubt or limit in the source that a reader should know. Empty keeps the current one.",
    )

    @field_validator("problem", "caveat")
    @classmethod
    def _blank_if_none(cls, value: str) -> str:
        return _without_empty_words(value)


class Section(ContractModel):
    """One section of the narrative."""

    id: str = Field(
        pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,31}$",
        description="A short local ID for this section, such as s1. Unique within the outline.",
    )
    purpose: str = Field(max_length=300, description="What this section does for the reader.")
    structure: SectionStructure = Field(description="The proposed shape of the section.")
    discovery_ids: list[str] = Field(
        max_length=MAX_DISCOVERIES,
        description="IDs (such as D1) of recorded discoveries this section may draw on. At least one.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="IDs of earlier sections the reader must have read first. Only earlier sections.",
    )


class Conclusion(ContractModel):
    takeaway: str = Field(
        default="",
        max_length=500,
        description="What the reader should take away. Do not promise more than the evidence shows.",
    )
    uncertainties: list[str] = Field(
        default_factory=list,
        max_length=5,
        description=(
            "What remains uncertain or unsupported. Required whenever a section relies on "
            "abstract-only or excerpt-only evidence, or on a discovery that has a caveat."
        ),
    )


class EnrichmentLead(ContractModel):
    """An optional investigation that could enrich a section. Never required by it."""

    section_id: str = Field(description="The section this could enrich.")
    lead: str = Field(max_length=300, description="What could be investigated next.")
    why: str = Field(max_length=300, description="What it might add.")


class Outline(ContractModel):
    """The narrative outline: an ordered path through recorded discoveries."""

    subject: str = Field(max_length=200, description="The conceptual destination of the narrative.")
    angle: str = Field(max_length=300, description="The particular question or perspective explored.")
    opening_section_id: str = Field(
        description="The ID of the first section: it introduces the most compelling discovery."
    )
    sections: list[Section] = Field(
        max_length=MAX_SECTIONS,
        description=f"Ordered sections, at most {MAX_SECTIONS}. The opening section comes first.",
    )
    conclusion: Conclusion
    enrichment_leads: list[EnrichmentLead] = Field(
        default_factory=list,
        max_length=MAX_ENRICHMENT_LEADS,
        description="Optional investigations that could enrich a section.",
    )


class Direction(ContractModel):
    """One way the reader could continue after this outline. A suggestion, not a finding."""

    destination: str = Field(
        max_length=80,
        description=(
            "A short, specific label for where this leads, such as 'Who volunteers for cave studies?'. "
            "Never 'Learn more', 'Go deeper' or a teaser that hides the destination."
        ),
    )
    connection: str = Field(
        max_length=250,
        description=(
            "One plain sentence on why this follows from the outline. Do not state as fact anything the "
            "research did not show; ask it as a question instead."
        ),
    )
    from_discovery_id: str = Field(description="The recorded discovery it grows from, such as D2.")
    lead_url: str = Field(
        default="",
        description=(
            "Optional. A promising page this run found but did not use, as a starting point. Copy its URL "
            "exactly from a search result or a page's links."
        ),
    )
    action_cue: str = Field(
        default="",
        max_length=40,
        description="Optional. The kind of turn, in a few words, such as 'Trace the history' or 'Cross into ecology'.",
    )


# --- What the application builds ---


class SourceRecord(ContractModel):
    id: str
    url: str
    title: str
    domain: str
    was_read: bool
    citation: str = ""  # authors, year and journal, for papers from scholarly search


class ResolvedDiscovery(ContractModel):
    """A stored discovery with its application-assigned ID and checked evidence status."""

    id: str
    headline: str
    claim: str
    why_interesting: str
    kind: DiscoveryKind
    caveat: str
    evidence_quote: str
    evidence_status: EvidenceStatus
    claim_check: ClaimCheckStatus
    source_id: str


class ResolvedDirection(ContractModel):
    """A checked direction with its application-assigned ID. Nothing in it has been researched."""

    id: str
    destination: str
    connection: str
    action_cue: str
    from_discovery_id: str
    lead_url: str
    lead_title: str


SourceType = Literal["general_web", "niche_site", "scholarly", "archive"]

MAX_PLAN_REVISIONS = 2  # after the first plan, the model may revise it this many times


class Plan(ContractModel):
    """The model's plan for the investigation, recorded before it searches (record_plan)."""

    understanding: str = Field(
        min_length=20,
        max_length=500,
        description=(
            "In your own words: what the user is curious about, and what a curious reader would most "
            "want to find out. Look past the obvious definition."
        ),
    )
    tags: list[str] = Field(
        min_length=1,
        max_length=6,
        description="Short lowercase topic tags for this curiosity, such as 'maritime history'.",
    )
    search_intent: str = Field(
        min_length=5,
        max_length=200,
        description="What the searching is for, such as 'find little-known stories and primary sources'.",
    )
    angles: list[str] = Field(
        min_length=1,
        max_length=4,
        description="Distinct angles or questions to investigate, each specific enough to search for.",
    )
    seeking: list[DiscoveryKind] = Field(
        min_length=1,
        max_length=5,
        description="The kinds of discoveries worth looking for here, most promising first.",
    )
    source_types: list[SourceType] = Field(
        min_length=1,
        max_length=4,
        description=(
            "Where good material is likely to be: general_web, niche_site (small independent sites and "
            "specialist blogs), scholarly or archive."
        ),
    )

    @field_validator("tags", "angles")
    @classmethod
    def _clean(cls, values: list[str], info) -> list[str]:
        """Trim, drop blanks and repeats (ignoring case); tags are also lowercased."""
        kept: dict[str, str] = {}
        for value in (" ".join(v.split()) for v in values):
            if value:
                kept.setdefault(value.lower(), value.lower() if info.field_name == "tags" else value)
        if not kept:
            raise ValueError("give at least one that is not blank")
        return list(kept.values())


class ResearchResult(ContractModel):
    """The structured result of a run."""

    status: ResultStatus
    query: str
    plan: Plan | None = None
    outline: Outline | None
    directions: list[ResolvedDirection] = Field(default_factory=list)
    discoveries: list[ResolvedDiscovery]
    sources: list[SourceRecord]
    unused_discovery_ids: list[str]
    validation_errors: list[str]
    limitations: list[str]
