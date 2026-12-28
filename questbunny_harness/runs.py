"""Saves each run to a JSON file, so runs can be compared after prompt changes.

A run file holds the task, the outcome, the research trail, the text each
source showed the model, the agent's report and the evidence check. The source
texts make it possible to re-check a run's discoveries later without searching
again. Run files stay on this computer: the runs folder is in .gitignore.
"""

import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from questbunny_harness.evidence import ReviewedReport
from questbunny_harness.schemas import ResearchReport
from questbunny_harness.trail import ResearchTrail

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
MAX_SLUG_CHARS = 40


def save_run(
    *,
    task: str,
    model: str,
    outcome: str,
    trail: ResearchTrail,
    report: ResearchReport | None,
    reviewed: ReviewedReport | None,
    stats: dict[str, Any],
    now: datetime | None = None,
) -> Path:
    """Write one run to RUNS_DIR and return the file's path.

    Args:
        outcome: "answered", "no_report" (stopped or ended without a report), or
            an error description.
    """
    now = now or datetime.now(timezone.utc)
    record = {
        "task": task,
        "model": model,
        "finished_at": now.isoformat(timespec="seconds"),
        "outcome": outcome,
        "stats": stats,
        "trail": {
            "steps": [asdict(step) for step in trail.steps],
            "searches_used": trail.searches_used,
            "reads_used": trail.reads_used,
            "leads_known": len(trail.leads),
        },
        "sources": {source_id: asdict(source) for source_id, source in trail.sources.items()},
        "report": report.model_dump() if report is not None else None,
        "evidence_check": _reviewed(reviewed),
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = _free_path(f"{now:%Y-%m-%d_%H%M%S}_{_slug(task)}")
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _reviewed(reviewed: ReviewedReport | None) -> dict[str, Any] | None:
    if reviewed is None:
        return None
    return {
        "verified": len(reviewed.verified),
        "excerpt_only": len(reviewed.excerpt_only),
        "rejected": len(reviewed.rejected),
        "accepted": [
            {"status": item.status, "url": item.url, "title": item.title, **item.discovery.model_dump()}
            for item in reviewed.accepted
        ],
        "rejected_discoveries": [
            {"reason": item.reason, **item.discovery.model_dump()} for item in reviewed.rejected
        ],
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
