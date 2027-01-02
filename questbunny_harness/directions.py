"""Directions: where a reader could go after this Dig (QuestBunny's Burrow Bubbles).

The model proposes them with its outline. The application checks what can be checked:
how many there are, that each grows from a recorded discovery, that any page it names was
really seen in this run, that labels are specific, and that no two lead to the same place.
Whether a direction is surprising or worth following is a reader's judgment.

A direction is a suggestion. Nobody has researched it yet, so it is never evidence.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from questbunny_harness import queries
from questbunny_harness.schemas import MAX_DIRECTIONS, MIN_DIRECTIONS, Direction, ResolvedDirection

if TYPE_CHECKING:
    from questbunny_harness.trail import ResearchTrail

# A label made only of these words says nothing about where it goes ("Learn more about this").
_VAGUE_WORDS = frozenset(
    "learn read find out discover explore see know dig go going look delve dive continue keep next step "
    "more further deeper deep beyond about this that it topic subject story history facts related other "
    "another something else interesting surprising mystery secrets hidden truth into here there".split()
)

# Left out when labels are compared, so "How do squid hunt?" matches "How squid hunt".
_QUESTION_WORDS = frozenset("do does did can could would should will has have had be been who which when where".split())


def validate_directions(directions: Sequence[Direction], subject: str, trail: "ResearchTrail") -> list[str]:
    """Problems for the model to fix, in the order of the directions."""
    errors: list[str] = []
    if not MIN_DIRECTIONS <= len(directions) <= MAX_DIRECTIONS:
        errors.append(
            f"directions has {len(directions)} entries. Give {MIN_DIRECTIONS} to {MAX_DIRECTIONS} distinct "
            "ways to continue, usually 3."
        )
    known = [item.id for item in trail.discoveries.accepted]
    for number, direction in enumerate(directions, 1):
        label = f"Direction {number} ({direction.destination.strip()!r})"
        words = queries.words(direction.destination)
        if not direction.destination.strip():
            errors.append(f"Direction {number} has an empty destination.")
        elif words <= _VAGUE_WORDS and direction.destination.isascii():
            errors.append(f"{label} is too vague. Name the specific place, person, object, idea or question it leads to.")
        elif _same(direction.destination, subject):
            errors.append(f"{label} repeats the subject of this outline instead of leading somewhere new.")
        if not direction.connection.strip():
            errors.append(f"{label} has an empty connection. Say why it follows from this outline.")
        if _discovery_id(direction) not in known:
            errors.append(
                f"{label} grows from unknown discovery {direction.from_discovery_id!r}. "
                f"Recorded discoveries: {', '.join(known) or 'none'}."
            )
        if direction.lead_url.strip() and trail.lead_for(direction.lead_url.strip()) is None:
            errors.append(
                f"{label} names a lead_url that did not appear in this run. Copy one from a search result or a "
                "page's links, or leave it empty."
            )
        for earlier_number, earlier in enumerate(directions[: number - 1], 1):
            if _same(direction.destination, earlier.destination):
                errors.append(f"{label} leads to the same place as direction {earlier_number}. Make them different.")
                break
    return errors


def resolve(directions: Sequence[Direction], trail: "ResearchTrail") -> list[ResolvedDirection]:
    """The directions for the result, with IDs the application assigns (B1, B2, ...)."""
    resolved = []
    for number, direction in enumerate(directions, 1):
        lead = trail.lead_for(direction.lead_url.strip()) if direction.lead_url.strip() else None
        resolved.append(
            ResolvedDirection(
                id=f"B{number}",
                destination=direction.destination.strip(),
                connection=direction.connection.strip(),
                action_cue=direction.action_cue.strip(),
                from_discovery_id=_discovery_id(direction),
                # A page that was never seen is not passed on, even in a degraded result.
                lead_url=lead.url if lead else "",
                lead_title=lead.label if lead else "",
            )
        )
    return resolved


def _discovery_id(direction: Direction) -> str:
    return direction.from_discovery_id.strip().upper()


def _same(first: str, second: str) -> bool:
    if " ".join(first.casefold().split()) == " ".join(second.casefold().split()):
        return True
    a, b = (" ".join(queries.words(text) - _QUESTION_WORDS) for text in (first, second))
    return queries.similar(a, b)
