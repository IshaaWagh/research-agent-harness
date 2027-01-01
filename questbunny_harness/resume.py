"""Continues a saved run that stopped before it finished.

The application's state is rebuilt from the run file: the plan, the searches and
reads already used, every source text and the discoveries. Discoveries go through
the evidence check again, so nothing is trusted just because it was in the file.

The old conversation is not replayed. Gemini ties its replies to hidden signatures
that are not saved, and another model could not use them anyway. Instead the model gets
a briefing with the same material, so a run can continue on a different model or day.
"""

import ast
import json
from pathlib import Path
from typing import Any

from pydantic.alias_generators import to_camel

from questbunny_harness import runs
from questbunny_harness.schemas import Discovery, Plan
from questbunny_harness.trail import PAPERS, Lead, ResearchTrail, Source, Step
from questbunny_harness.web_search import UNTRUSTED_NOTICE, normalize_url, source_id_for

FINISHED = ("complete", "degraded", "insufficient_evidence")
LATEST = "latest"


class ResumeError(Exception):
    """The run cannot be resumed. The message is safe to show the user."""


def load_run(where: str) -> tuple[Path, dict[str, Any]]:
    """Read a saved run that can be continued: a file, or "latest" for the newest one."""
    if where == LATEST:
        return _latest()
    path = Path(where)
    record = _read(path)
    if record is None:
        raise ResumeError(f"{where} is not a readable run file. Saved runs are in {runs.RUNS_DIR}.")
    if _finished(record):
        raise ResumeError(f"{path.name} already finished, so there is nothing to resume.")
    if not _has_progress(record):
        raise ResumeError(f"{path.name} stopped before it found anything. Start a new run instead.")
    return path, record


def restore(record: dict[str, Any], trail: ResearchTrail) -> None:
    """Put a saved run's state into a new trail, and prepare the briefing for the model."""
    try:
        _restore(record, trail)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ResumeError(f"The run file is damaged or too old to resume ({type(error).__name__}).") from error
    trail.briefing = briefing(trail)


def _restore(record: dict[str, Any], trail: ResearchTrail) -> None:
    saved = record["trail"]
    trail.task = record["task"]
    trail.plan = _plan(record)
    trail.plan_revisions = saved.get("plan_revisions", 0)
    trail.steps.extend(Step(**step) for step in saved["steps"])
    trail._searches, trail._reads = saved["searches_used"], saved["reads_used"]

    for source_id, source in record["sources"].items():
        trail.sources[source_id] = Source(**source)
    # Older files have no list of leads; the sources themselves are then the leads.
    leads = saved.get("leads") or [
        {"url": s.url, "source_id": s.source_id, "label": s.title, "found_by": "an earlier session"}
        for s in trail.sources.values()
    ]
    for lead in leads:
        trail.leads[normalize_url(lead["url"])] = Lead(**lead)

    for step in trail.steps:
        if step.kind == "read":
            trail._read_urls.setdefault(normalize_url(step.target), step.number)
            for source in trail.sources.values():
                if source.source_id in step.source_ids or (source.page_text and source_id_for(step.target) == source.source_id):
                    trail._read_urls.setdefault(normalize_url(source.url), step.number)
        elif step.counted:
            trail._queries.append((step.number, *_query_of(step.target)))

    found = record["discoveries"]
    names = set(Discovery.model_fields)
    for item in found["accepted"]:
        trail.discoveries.propose(Discovery(**{k: v for k, v in item.items() if k in names}))


def _plan(record: dict[str, Any]) -> Plan | None:
    plan = (record.get("result") or {}).get("plan")
    if plan is None:
        return None
    return Plan(**{name: plan[to_camel(name)] for name in Plan.model_fields})


def _query_of(target: str) -> tuple[str, str]:
    """The query and where it looked, from a search step such as "'octopus' on example.org"."""
    for marker, scope in ((" in papers", PAPERS), ("", "")):
        if marker and not target.endswith(marker):
            continue
        quoted = target.removesuffix(marker)
        try:
            return ast.literal_eval(quoted), scope
        except (SyntaxError, ValueError):
            pass
    quoted, _, site = target.rpartition(" on ")
    return ast.literal_eval(quoted), site


def briefing(trail: ResearchTrail) -> str:
    """The first message of a resumed run: the task, and everything found so far."""
    accepted = trail.discoveries.accepted
    progress = {
        "plan": trail.plan.model_dump() if trail.plan else None,
        "steps_so_far": trail.summary(),
        "searches_left": trail.max_searches - trail.searches_used,
        "reads_left": trail.max_reads - trail.reads_used,
        "recorded_discoveries": [
            {"discovery_id": item.id, "evidence": item.status, **item.discovery.model_dump()} for item in accepted
        ],
    }
    next_step = (
        "The plan is already recorded, so do not record it again unless it needs revising."
        if trail.plan
        else "No plan was recorded yet, so call record_plan first."
    )
    return (
        f"{trail.task}\n\n"
        "This run was interrupted and is now continuing. Everything below was found earlier in this same run. "
        f"{next_step} The recorded discoveries count and keep their IDs; do not record them again. You may quote "
        "the source texts below as evidence, using their source_id. Do not repeat earlier searches. Record any "
        "further discoveries you still need, then call finish.\n\n"
        f"PROGRESS SO FAR:\n{json.dumps(progress, ensure_ascii=False, indent=1)}\n\n"
        f"SOURCE TEXTS ({UNTRUSTED_NOTICE}):\n{json.dumps(_source_texts(trail), ensure_ascii=False, indent=1)}"
    )


def _source_texts(trail: ResearchTrail) -> list[dict[str, Any]]:
    shown: list[dict[str, Any]] = []
    pages: set[str] = set()
    for source in trail.sources.values():
        if source.page_text in pages:
            continue  # the same page under its address after a redirect
        item: dict[str, Any] = {"source_id": source.source_id, "title": source.title, "url": source.url}
        if source.page_text:
            pages.add(source.page_text)
            item["page_text"] = source.page_text
        elif source.abstract:
            item |= {"citation": source.citation, "abstract": source.abstract}
        else:
            item["excerpts"] = source.excerpts
        shown.append(item)
    return shown


def _latest() -> tuple[Path, dict[str, Any]]:
    """The newest run with something to continue, leaving out runs that were already continued."""
    continued: set[str] = set()
    for path in sorted(runs.RUNS_DIR.glob("*.json"), reverse=True):  # names start with the time
        record = _read(path)
        if record is None:
            continue
        if record.get("resumed_from"):
            continued.add(record["resumed_from"])
        if path.name not in continued and not _finished(record) and _has_progress(record):
            return path, record
    raise ResumeError(f"There is no unfinished run to resume in {runs.RUNS_DIR}.")


def _read(path: Path) -> dict[str, Any] | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and {"task", "trail", "sources", "discoveries"} <= set(record) else None


def _finished(record: dict[str, Any]) -> bool:
    return (record.get("result") or {}).get("status") in FINISHED


def _has_progress(record: dict[str, Any]) -> bool:
    return bool(record["sources"] or (record.get("result") or {}).get("plan"))
