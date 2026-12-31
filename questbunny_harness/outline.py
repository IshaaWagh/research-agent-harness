"""Checks an outline against the application's stored discoveries.

Everything here is deterministic. Whether the narrative is *good* is the model's
editorial judgment; whether it is *well formed and supported* is checked here:

- there are enough evidence-backed discoveries for a narrative
- section IDs are unique, and the opening section exists and comes first
- every section draws on at least one stored discovery, by ID
- dependencies exist, point only to earlier sections, and never to the opening
- the conclusion admits uncertainty wherever the evidence is weak
- enrichment leads refer to real sections and are optional by construction: they
  have no IDs, so no section can depend on one

Errors block the outline and are sent back to the model. Warnings do not block;
they end up in the result's limitations.
"""

from collections import Counter
from dataclasses import dataclass, field

from questbunny_harness.discoveries import DiscoveryStore
from questbunny_harness.schemas import MIN_DISCOVERIES_FOR_NARRATIVE, Outline


@dataclass
class Validation:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_outline(outline: Outline, store: DiscoveryStore) -> Validation:
    result = Validation()
    errors = result.errors
    accepted = {item.id: item for item in store.accepted}
    known = ", ".join(accepted) or "none"

    if len(accepted) < MIN_DISCOVERIES_FOR_NARRATIVE:
        errors.append(
            f"Only {len(accepted)} evidence-backed discoveries are recorded, and a narrative needs at least "
            f"{MIN_DISCOVERIES_FOR_NARRATIVE}. Record more discoveries, or call finish with "
            "insufficient_evidence_reason instead of an outline."
        )
    if not outline.subject.strip():
        errors.append("subject is empty.")
    if not outline.angle.strip():
        errors.append("angle is empty.")
    if not outline.conclusion.takeaway.strip():
        errors.append("conclusion.takeaway is empty.")
    if not outline.sections:
        errors.append("sections is empty. Provide at least one section.")
        return result

    ids = [section.id for section in outline.sections]
    for section_id, count in Counter(ids).items():
        if count > 1:
            errors.append(f"Section id {section_id!r} is used {count} times. Section ids must be unique.")

    if outline.opening_section_id not in ids:
        errors.append(
            f"opening_section_id {outline.opening_section_id!r} does not match any section id ({', '.join(ids)})."
        )
    elif ids[0] != outline.opening_section_id:
        errors.append(
            f"The opening section {outline.opening_section_id!r} must be the first section, but the first is {ids[0]!r}."
        )

    used: set[str] = set()
    earlier: set[str] = set()
    for section in outline.sections:
        label = f"Section {section.id!r}"
        if not section.purpose.strip():
            errors.append(f"{label} has an empty purpose.")
        if not section.discovery_ids:
            errors.append(f"{label} lists no discovery_ids. Every section needs at least one recorded discovery.")
        for discovery_id, count in Counter(section.discovery_ids).items():
            if count > 1:
                errors.append(f"{label} lists discovery {discovery_id!r} {count} times.")
        for discovery_id in dict.fromkeys(section.discovery_ids):
            if discovery_id in accepted:
                used.add(discovery_id)
            else:
                errors.append(f"{label} refers to unknown discovery {discovery_id!r}. Recorded discoveries: {known}.")

        for dependency in dict.fromkeys(section.depends_on):
            if dependency == section.id:
                errors.append(f"{label} depends on itself.")
            elif dependency not in ids:
                errors.append(f"{label} depends on unknown section {dependency!r}.")
            elif dependency not in earlier:
                errors.append(f"{label} depends on {dependency!r}, which does not come before it.")
        if section.id == outline.opening_section_id and section.depends_on:
            errors.append("The opening section must not depend on other sections.")
        earlier.add(section.id)

        statuses = {accepted[d].status for d in section.discovery_ids if d in accepted}
        if statuses == {"excerpt_only"}:
            result.warnings.append(
                f"{label} rests only on evidence found in search excerpts, not in pages that were read."
            )
        elif "abstract_only" in statuses and "verified" not in statuses:
            result.warnings.append(
                f"{label} rests on paper abstracts, which report a study's findings; the papers were not read."
            )

    weak = sorted(
        d for d in used if accepted[d].status != "verified" or accepted[d].discovery.caveat.strip()
    )
    if weak and not [u for u in outline.conclusion.uncertainties if u.strip()]:
        errors.append(
            "conclusion.uncertainties is empty, but the outline uses discoveries whose evidence is "
            f"abstract-only, excerpt-only or that carry a caveat ({', '.join(weak)}). Name what remains uncertain."
        )

    for lead in outline.enrichment_leads:
        if lead.section_id not in ids:
            errors.append(f"An enrichment lead refers to unknown section {lead.section_id!r}.")
        if not lead.lead.strip() or not lead.why.strip():
            errors.append("Every enrichment lead needs both a lead and a reason.")
    return result
