"""Schemas for the research engine.

There are two kinds of models here:

- Proposals the model makes through tools: `Discovery` (record_discovery) and
  the outline pieces (finish). Their field descriptions are sent to the model as
  part of each tool's schema, so they are written as instructions to it.
- The result the application builds and owns: `ResearchResult`. Discoveries in it
  are the application's stored, checked copies, and the outline refers to them
  by ID, so the model can never change evidence through the outline.

Python code and the model's tool inputs use snake_case. Serialized output
(`model_dump(by_alias=True)`) uses the camelCase names of the external contract.
"""

from typing import Literal

from pydantic import AliasGenerator, BaseModel, ConfigDict, Field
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

EvidenceStatus = Literal["verified", "excerpt_only"]

# complete: validated outline. degraded: the outline still failed validation after
# the allowed corrections. insufficient_evidence: not enough supported material
# for a narrative. partial: the run ended before the model finished.
ResultStatus = Literal["complete", "degraded", "insufficient_evidence", "partial"]

MAX_DISCOVERIES = 6
MIN_DISCOVERIES_FOR_NARRATIVE = 2
MAX_SECTIONS = 6
MAX_ENRICHMENT_LEADS = 4
MAX_CORRECTIONS = 2  # after a failed finish, the model may correct this many times


class ContractModel(BaseModel):
    """Validates with snake_case names, serializes with camelCase aliases."""

    model_config = ConfigDict(alias_generator=AliasGenerator(serialization_alias=to_camel))


# --- What the model proposes ---


class Discovery(ContractModel):
    """One evidence-backed finding, proposed by the model."""

    headline: str = Field(
        min_length=3,
        max_length=150,
        description="A short, intriguing headline for the discovery.",
    )
    claim: str = Field(
        min_length=10,
        max_length=600,
        description="What the source says, in your own words. Claim no more than the quote supports.",
    )
    why_interesting: str = Field(
        min_length=10,
        max_length=400,
        description="Why a curious reader would find this surprising or worth exploring.",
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
            "supporting the claim. Use ... between parts if you skip words."
        ),
    )
    caveat: str = Field(
        default="",
        max_length=300,
        description="Optional. Any doubt, limit or disagreement a reader should know about this claim.",
    )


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
            "excerpt-only evidence or on a discovery that has a caveat."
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


# --- What the application builds ---


class SourceRecord(ContractModel):
    id: str
    url: str
    title: str
    domain: str
    was_read: bool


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
    source_id: str


class ResearchResult(ContractModel):
    """The structured result of a run."""

    status: ResultStatus
    query: str
    outline: Outline | None
    discoveries: list[ResolvedDiscovery]
    sources: list[SourceRecord]
    unused_discovery_ids: list[str]
    validation_errors: list[str]
    limitations: list[str]
