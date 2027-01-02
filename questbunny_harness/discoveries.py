"""The application's record of discoveries.

The model only proposes discoveries (record_discovery). Each proposal is checked
at once against the text the tools returned. Accepted ones are stored here under
IDs the application assigns (D1, D2, ...); the outline refers to them by ID, so
the model can never rewrite evidence afterwards. Rejected proposals are kept
with their reasons.

Safe to use from tool calls that run at the same time.
"""

import threading
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from questbunny_harness.evidence import CheckedDiscovery, RejectedDiscovery, assess, evidence_status
from questbunny_harness.schemas import MAX_DISCOVERIES, ClaimCheck, Discovery

if TYPE_CHECKING:
    from questbunny_harness.trail import Source

EXCERPT_ONLY_HINT = (
    "The quote was found only in a search excerpt. Read the page with read_page to "
    "verify it; it is then marked verified automatically."
)
ABSTRACT_ONLY_HINT = (
    "The quote comes from the paper's abstract, so present it as what the study reports. If the "
    "search result gave an open_access_url, reading it may show more."
)
REJECTED_HINT = (
    "Not recorded. Fix the quote (copy the words exactly), use the right source_id, "
    "read the page to find better evidence, or drop this discovery."
)


class DiscoveryStore:
    def __init__(self, sources: "dict[str, Source]", max_discoveries: int = MAX_DISCOVERIES):
        self._sources = sources  # the trail's source texts; read at check time
        self.max_discoveries = max_discoveries
        self._accepted: list[CheckedDiscovery] = []
        self._rejected: list[RejectedDiscovery] = []
        self._lock = threading.Lock()

    def propose(self, discovery: Discovery) -> dict[str, Any]:
        """Check a proposal and store it if the evidence holds. Returns the tool result."""
        with self._lock:
            if len(self._accepted) >= self.max_discoveries:
                return {
                    "status": "limit_reached",
                    "message": f"{self.max_discoveries} discoveries are already recorded. Call finish.",
                }
            source = self._sources.get(discovery.source_id.strip())
            outcome = assess(discovery, source, self._accepted)
            if outcome.reason is not None:
                self._rejected.append(RejectedDiscovery(discovery, outcome.reason))
                result: dict[str, Any] = {
                    "status": "rejected",
                    "reason": outcome.reason,
                    "message": REJECTED_HINT,
                    "slots_left": self.max_discoveries - len(self._accepted),
                }
                if outcome.duplicate_of is not None:
                    result["existing_discovery_id"] = outcome.duplicate_of.id
                return result

            assert source is not None and outcome.status is not None
            item = CheckedDiscovery(
                id=f"D{len(self._accepted) + 1}",
                discovery=discovery,
                status=outcome.status,
                url=source.url,
                title=source.title,
            )
            self._accepted.append(item)
            result = {
                "status": "recorded",
                "discovery_id": item.id,
                "evidence": item.status,
                "discoveries_recorded": len(self._accepted),
                "slots_left": self.max_discoveries - len(self._accepted),
            }
            if item.status == "excerpt_only":
                result["message"] = EXCERPT_ONLY_HINT
            elif item.status == "abstract_only":
                result["message"] = ABSTRACT_ONLY_HINT
            return result

    def apply_check(self, check: ClaimCheck) -> None:
        """Apply the model's verdict on one discovery's wording. The quote and source never change."""
        with self._lock:
            item = next((i for i in self._accepted if i.id == check.discovery_id.strip().upper()), None)
            if item is None:
                return  # an unknown ID changes nothing; the discovery it missed stays unchecked
            new = {name: getattr(check, name).strip() for name in ("headline", "claim", "why_interesting", "caveat")}
            changes = {name: text for name, text in new.items() if text and text != getattr(item.discovery, name)}
            problem = check.problem
            if changes:
                try:
                    corrected = Discovery(**{**item.discovery.model_dump(), **changes})
                except ValidationError:
                    problem = problem or "the corrected text was too short to use"
                else:
                    item.original = item.original or item.discovery
                    item.discovery = corrected
                    item.claim_check, item.claim_problem = "corrected", problem
                    return
            if problem:
                item.claim_check, item.claim_problem = "flagged", problem
            elif item.claim_check == "unchecked":
                item.claim_check = "kept"

    @property
    def accepted(self) -> list[CheckedDiscovery]:
        """Accepted discoveries in order. Evidence status is current: a page read
        after a discovery was recorded upgrades it from excerpt_only to verified."""
        with self._lock:
            for item in self._accepted:
                source = self._sources[item.discovery.source_id.strip()]
                item.status = evidence_status(item.discovery, source)
            return list(self._accepted)

    @property
    def rejected(self) -> list[RejectedDiscovery]:
        with self._lock:
            return list(self._rejected)

    @property
    def verified(self) -> list[CheckedDiscovery]:
        return [item for item in self.accepted if item.status == "verified"]

    @property
    def excerpt_only(self) -> list[CheckedDiscovery]:
        return [item for item in self.accepted if item.status == "excerpt_only"]

    def get(self, discovery_id: str) -> CheckedDiscovery | None:
        return next((item for item in self.accepted if item.id == discovery_id), None)
