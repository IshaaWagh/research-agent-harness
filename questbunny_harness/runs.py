"""Saves each run to a JSON file, so runs can be compared after prompt changes.

A run file holds the task, the outcome, the research trail, the text each
source showed the model, every discovery the model proposed (accepted ones with
their evidence status, rejected ones with the reason) and the result. The result
uses the camelCase names of the external contract; the rest is snake_case. The
source texts make it possible to re-check a run later without searching again.
Run files stay on this computer: the runs folder is in .gitignore.
"""

import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from questbunny_harness.schemas import ResearchResult
from questbunny_harness.trail import ResearchTrail

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
MAX_SLUG_CHARS = 40


def save_run(
    *,
    task: str,
    model: str,
    outcome: str,
    trail: ResearchTrail,
    result: ResearchResult | None,
    stats: dict[str, Any],
    now: datetime | None = None,
) -> Path:
    """Write one run to RUNS_DIR and return the file's path.

    Args:
        outcome: "complete", "degraded", "insufficient_evidence" or "partial"
            (the result's status), or an error description.
        result: The result, including a partial one built after a failure.
    """
    now = now or datetime.now(timezone.utc)
    record = {
        "task": task,
        "model": model,
        "finished_at": now.isoformat(timespec="seconds"),
        "outcome": outcome,
        "resumed_from": trail.resumed_from or None,
        "stats": stats,
        "budget": trail.budget.snapshot(),
        "trail": {
            "steps": [asdict(step) for step in trail.steps],
            "searches_used": trail.searches_used,
            "reads_used": trail.reads_used,
            "leads_known": len(trail.leads),
            "leads": [asdict(lead) for lead in trail.leads.values()],
            "plan_revisions": trail.plan_revisions,
        },
        "sources": {source_id: asdict(source) for source_id, source in trail.sources.items()},
        "discoveries": _discoveries(trail),
        "result": result.model_dump(by_alias=True, mode="json") if result is not None else None,
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = _free_path(f"{now:%Y-%m-%d_%H%M%S}_{_slug(task)}")
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _discoveries(trail: ResearchTrail) -> dict[str, Any]:
    store = trail.discoveries
    return {
        "accepted": [
            {"id": item.id, "status": item.status, "url": item.url, "title": item.title, **item.discovery.model_dump(),
             "claim_check": item.claim_check, "claim_problem": item.claim_problem,
             "original": item.original.model_dump() if item.original else None}
            for item in store.accepted
        ],
        "rejected": [{"reason": item.reason, **item.discovery.model_dump()} for item in store.rejected],
    }


def _slug(task: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-")
    return slug[:MAX_SLUG_CHARS].rstrip("-") or "run"


def _free_path(stem: str) -> Path:
    path = RUNS_DIR / f"{stem}.json"
    number = 2
    while path.exists():
        path = RUNS_DIR / f"{stem}_{number}.json"
        number += 1
    return path
