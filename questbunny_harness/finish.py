"""The end of a run: validating the model's outline and building the result.

The model calls `finish` with an outline (or with `insufficient_evidence_reason`
when the evidence cannot support a narrative). The application then decides:

- valid outline -> first the claim check (claims.py): the model compares every claim
  with its source and calls `finish` again with its verdicts. Then a "complete" result.
- invalid outline -> the errors go back to the model, which may correct it up to
  MAX_CORRECTIONS times.
- still invalid -> a clearly marked "degraded" result that keeps the outline as
  submitted together with its validation errors (nothing is silently dropped),
  or "insufficient_evidence" if there are too few supported discoveries.
- the run ends without `finish` (model-call limit, Gemini outage) -> a "partial"
  result built from the discoveries recorded so far, never an empty loss. If it ended
  during the claim check, the outline that was already valid is kept too.

The result is built from the application's stored discoveries and sources. The
model's outline only refers to them by ID.
"""

import threading
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from questbunny_harness import claims
from questbunny_harness.directions import resolve, validate_directions
from questbunny_harness.outline import validate_outline
from questbunny_harness.schemas import (
    MAX_CORRECTIONS,
    MAX_DIRECTIONS,
    MAX_DISCOVERIES,
    MAX_ENRICHMENT_LEADS,
    MAX_SECTIONS,
    MIN_DIRECTIONS,
    MIN_DISCOVERIES_FOR_NARRATIVE,
    ClaimCheck,
    Conclusion,
    Direction,
    EnrichmentLead,
    Outline,
    ResearchResult,
    ResolvedDiscovery,
    ResultStatus,
    Section,
    SourceRecord,
)

MAX_REVIEW_REQUESTS = 2  # asked once more if the model ignores the first request

if TYPE_CHECKING:
    from questbunny_harness.trail import ResearchTrail


class FinishArgs(BaseModel):
    """The model's input to `finish`. Everything is optional so that the model can also
    finish with only `insufficient_evidence_reason`."""

    subject: str = Field(default="", max_length=200, description="The conceptual destination of the narrative.")
    angle: str = Field(default="", max_length=300, description="The particular question or perspective explored.")
    opening_section_id: str = Field(
        default="", description="The ID of the first section, which introduces the most compelling discovery."
    )
    sections: list[Section] = Field(
        default_factory=list,
        max_length=MAX_SECTIONS,
        description=f"Ordered sections, at most {MAX_SECTIONS}, opening section first. They refer to recorded discoveries by ID.",
    )
    conclusion: Conclusion = Field(default_factory=Conclusion, description="The takeaway and what remains uncertain.")
    enrichment_leads: list[EnrichmentLead] = Field(
        default_factory=list,
        max_length=MAX_ENRICHMENT_LEADS,
        description="Optional investigations that could enrich a section. Never required by a section.",
    )
    directions: list[Direction] = Field(
        default_factory=list,
        max_length=MAX_DIRECTIONS,
        description=(
            f"Required with an outline: {MIN_DIRECTIONS} to {MAX_DIRECTIONS} clearly different ways the reader "
            "could continue from here, usually 3."
        ),
    )
    limitations: list[str] = Field(
        default_factory=list, max_length=5, description="Honest limits of this research, in plain words."
    )
    claim_checks: list[ClaimCheck] = Field(
        default_factory=list,
        max_length=MAX_DISCOVERIES,
        description=(
            "Only after the application replied check_claims: your verdict on every discovery it listed, "
            "with corrected text where the wording goes beyond the source."
        ),
    )
    insufficient_evidence_reason: str = Field(
        default="",
        max_length=500,
        description=(
            "Only when the recorded evidence cannot support a meaningful narrative: say why. "
            "Leave the outline fields empty in that case."
        ),
    )


class FinishState:
    """Tracks the end of one run. Safe to use from tool calls that run at the same time."""

    def __init__(self, trail: "ResearchTrail"):
        self._trail = trail
        self._lock = threading.Lock()
        self.failures = 0  # outlines rejected by validation so far
        self.review_requests = 0  # how often the model was asked to check its claims
        self._pending: tuple[Outline, list[Direction], list[str]] | None = None  # a valid outline waiting for that check
        self.result: ResearchResult | None = None  # set once the model's finish is final

    def submit(self, args: FinishArgs) -> dict[str, Any]:
        """Handle one call to `finish`. Returns the tool result for the model."""
        with self._lock:
            if self.result is not None:
                return {"status": "already_finished", "message": "The result is already final."}

            reason = args.insufficient_evidence_reason.strip()
            if reason:
                self.result = self._build("insufficient_evidence", None, [reason, *args.limitations])
                return {"status": "finished", "result_status": "insufficient_evidence"}

            outline = Outline(
                subject=args.subject,
                angle=args.angle,
                opening_section_id=args.opening_section_id,
                sections=args.sections,
                conclusion=args.conclusion,
                enrichment_leads=args.enrichment_leads,
            )
            if self.review_requests:  # verdicts given before the sources were shown mean nothing
                for verdict in args.claim_checks:
                    self._trail.discoveries.apply_check(verdict)
            # Checked after the corrections: a new caveat must show up in the conclusion.
            check = validate_outline(outline, self._trail.discoveries)
            check.errors += validate_directions(args.directions, args.subject, self._trail)
            if not check.errors:
                if self._needs_review(args):
                    self.review_requests += 1
                    self._pending = (outline, args.directions, [*args.limitations, *check.warnings])
                    return claims.review_request(self._trail, outline, args.directions)
                self.result = self._build(
                    "complete", outline, [*args.limitations, *check.warnings], directions=args.directions
                )
                return {"status": "finished", "result_status": "complete", "warnings": check.warnings}

            self.failures += 1
            if self.failures <= MAX_CORRECTIONS:
                return {
                    "status": "invalid",
                    "errors": check.errors,
                    "corrections_left": MAX_CORRECTIONS - self.failures + 1,
                    "message": "Fix these errors and call finish again. Record more discoveries or read pages if needed.",
                }

            enough = len(self._trail.discoveries.accepted) >= MIN_DISCOVERIES_FOR_NARRATIVE
            note = f"The outline still failed validation after {MAX_CORRECTIONS} corrections; see validationErrors."
            self.result = self._build(
                "degraded" if enough else "insufficient_evidence",
                outline if enough else None,
                [*args.limitations, note, *check.warnings],
                errors=check.errors,
                directions=args.directions if enough else None,
            )
            return {
                "status": "finished",
                "result_status": self.result.status,
                "errors": check.errors,
            }

    def partial(self, reason: str) -> ResearchResult:
        """A result for a run that ended before the model finished, built from what is recorded.
        Not stored: the model has not finished, so the run's own state is unchanged."""
        if self._pending is not None:
            outline, directions, limitations = self._pending
            return self._build("partial", outline, [reason, *limitations], directions=directions)
        return self._build("partial", None, [reason])

    def _needs_review(self, args: FinishArgs) -> bool:
        """Whether to show the model its claims next to their sources before accepting the outline."""
        if all(item.claim_check != "unchecked" for item in self._trail.discoveries.accepted):
            return False
        ignored = not args.claim_checks and self.review_requests < MAX_REVIEW_REQUESTS
        return (self.review_requests == 0 or ignored) and self._trail.budget.can_afford_call()

    @property
    def finished(self) -> bool:
        return self.result is not None

    def _build(
        self,
        status: ResultStatus,
        outline: Outline | None,
        limitations: list[str],
        errors: list[str] | None = None,
        directions: list[Direction] | None = None,
    ) -> ResearchResult:
        store = self._trail.discoveries
        accepted = store.accepted
        rejected = len(store.rejected)
        notes = list(limitations)
        if outline is not None:
            notes += claims.notes(self._trail)
        if rejected:
            notes.append(f"{rejected} proposed discoveries were rejected by the evidence check.")
        if self._trail.require_plan and self._trail.plan is None:
            notes.append("No research plan was recorded.")
        if self._trail.budget.wrap_up:
            notes.append(f"Research ended early: the {self._trail.budget.wrap_up} ran low and the model was asked to finish.")

        used = {d for section in outline.sections for d in section.discovery_ids} if outline else set()
        sources: dict[str, SourceRecord] = {}
        for item in accepted:
            source = self._trail.sources[item.discovery.source_id.strip()]
            sources.setdefault(
                source.source_id,
                SourceRecord(
                    id=source.source_id,
                    url=source.url,
                    title=source.title,
                    domain=(urlparse(source.url).hostname or "").removeprefix("www."),
                    was_read=source.was_read,
                    citation=source.citation,
                ),
            )
        return ResearchResult(
            status=status,
            query=self._trail.task,
            plan=self._trail.plan,
            outline=outline,
            directions=resolve(directions or [], self._trail),
            discoveries=[
                ResolvedDiscovery(
                    id=item.id,
                    headline=item.discovery.headline,
                    claim=item.discovery.claim,
                    why_interesting=item.discovery.why_interesting,
                    kind=item.discovery.kind,
                    caveat=item.discovery.caveat,
                    evidence_quote=item.discovery.evidence_quote,
                    evidence_status=item.status,
                    claim_check=item.claim_check,
                    source_id=item.discovery.source_id.strip(),
                )
                for item in accepted
            ],
            sources=list(sources.values()),
            unused_discovery_ids=[item.id for item in accepted if item.id not in used],
            validation_errors=list(errors or []),
            limitations=notes,
        )
