"""The claim check: each claim is compared with its source before the run may finish.

The evidence check (evidence.py) proves that a quote is real. It cannot tell whether
the claim built on it says more than the source does. So when the model hands in its
first valid outline, the application shows it every claim next to the text around its
quote and asks for a verdict on each. Corrections change the wording only, never the
quote or the source.

The judgment is still the model's own. It reduces exaggeration; it does not rule it out.
"""

from typing import TYPE_CHECKING, Any

from questbunny_harness.evidence import quote_context
from questbunny_harness.schemas import Direction, Outline
from questbunny_harness.web_search import UNTRUSTED_NOTICE

if TYPE_CHECKING:
    from questbunny_harness.trail import ResearchTrail

INSTRUCTIONS = (
    "The outline is valid. Before it becomes final, compare every headline, claim and why_interesting "
    "below with its source_text, the words around your quote. Look for: words or numbers stronger than "
    "the source's; a cause, motive or link the source does not state; a limit you dropped, such as "
    "'some', 'about', 'may' or 'one account'; doubt or disagreement in the source that you left out; "
    "and details the source does not give. Then call finish again with the outline and claim_checks: "
    "one entry for every discovery below. Where something goes too far, name it in `problem` and give "
    "the corrected text. Where nothing does, give only the discovery_id. Hold the subject, angle, section "
    "purposes, takeaway and the connections of your directions to the same standard, and do not add new facts."
)


def review_request(trail: "ResearchTrail", outline: Outline, directions: list[Direction]) -> dict[str, Any]:
    """The reply to a valid outline whose claims have not been checked yet."""
    return {
        "status": "check_claims",
        "message": INSTRUCTIONS,
        "source_text_note": UNTRUSTED_NOTICE,
        "discoveries": [
            {
                "discovery_id": item.id,
                "headline": item.discovery.headline,
                "claim": item.discovery.claim,
                "why_interesting": item.discovery.why_interesting,
                "caveat": item.discovery.caveat,
                "source_text": quote_context(
                    item.discovery.evidence_quote, trail.sources[item.discovery.source_id.strip()]
                ),
            }
            for item in trail.discoveries.accepted
        ],
        "takeaway": outline.conclusion.takeaway,
        "directions": [{"destination": d.destination, "connection": d.connection} for d in directions],
    }


def notes(trail: "ResearchTrail") -> list[str]:
    """What a reader should know about the claim check, for the result's limitations."""
    accepted = trail.discoveries.accepted
    found = [
        f"{item.id}: a problem with the wording was noted but not corrected: {item.claim_problem}"
        for item in accepted
        if item.claim_check == "flagged"
    ]
    unchecked = [item.id for item in accepted if item.claim_check == "unchecked"]
    if unchecked:
        found.append(f"The wording of {', '.join(unchecked)} was not compared with the source text before finishing.")
    return found
