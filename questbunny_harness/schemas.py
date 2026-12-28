"""The structured report the agent must finish with.

The agent returns this by calling a "ResearchReport" tool (LangChain's
ToolStrategy, passed to DeepAgents as `response_format`). Pydantic validates the
shape here; whether each quote really appears in a source is checked afterwards
by `evidence.check_report`, against the text the tools returned.

The field descriptions are sent to the model as part of the tool's schema, so
they are written as instructions to it.
"""

from typing import Literal

from pydantic import BaseModel, Field

DiscoveryKind = Literal[
    "unusual_phenomenon",
    "surprising_connection",
    "niche_detail",
    "fascinating_story",
    "unanswered_question",
]

MAX_DISCOVERIES = 6


class Discovery(BaseModel):
    """One evidence-backed finding."""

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


class ResearchReport(BaseModel):
    """The final report for the user. Call this once, when the research is done."""

    summary: str = Field(
        max_length=800,
        description=(
            "One to three sentences introducing the discoveries, or saying plainly that "
            "nothing useful was found. Put facts in discoveries, not here."
        ),
    )
    discoveries: list[Discovery] = Field(
        max_length=MAX_DISCOVERIES,
        description=f"Up to {MAX_DISCOVERIES} discoveries, the most fascinating first. May be empty.",
    )
