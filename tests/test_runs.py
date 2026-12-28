"""Tests for saving runs to JSON files."""

import json
from datetime import datetime, timezone

from fake_model import discovery
from fake_research import EXCERPT, OCTOPUS_ID, OCTOPUS_URL, PAGE_TEXT, fake_trail

from questbunny_harness import runs
from questbunny_harness.evidence import check_report
from questbunny_harness.schemas import Discovery, ResearchReport

NOW = datetime(2026, 12, 28, 9, 30, 5, tzinfo=timezone.utc)


def researched_trail():
    trail = fake_trail()
    trail.search("octopus")
    trail.read(OCTOPUS_URL)
    return trail


def save(trail, report=None, outcome="answered", now=NOW, task="Find odd octopus facts!"):
    reviewed = check_report(report, trail) if report else None
    return runs.save_run(
        task=task, model="google_genai:test", outcome=outcome, trail=trail,
        report=report, reviewed=reviewed, stats={"model_calls": 3}, now=now,
    )


def test_run_is_saved_with_everything_needed_to_recheck_it():
    trail = researched_trail()
    report = ResearchReport(summary="Arms!", discoveries=[
        Discovery(**discovery(OCTOPUS_ID, PAGE_TEXT, headline="Arms act alone")),
        Discovery(**discovery(OCTOPUS_ID, "these words were never in any source text", headline="Made up")),
    ])

    path = save(trail, report)

    assert path == runs.RUNS_DIR / "2026-12-28_093005_find-odd-octopus-facts.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["task"] == "Find odd octopus facts!"
    assert (record["model"], record["outcome"]) == ("google_genai:test", "answered")
    assert record["finished_at"] == "2026-12-28T09:30:05+00:00"
    assert record["stats"] == {"model_calls": 3}
    assert [s["kind"] for s in record["trail"]["steps"]] == ["search", "read"]
    assert record["trail"]["reads_used"] == 1
    assert record["sources"][OCTOPUS_ID]["page_text"] == PAGE_TEXT
    assert record["sources"][OCTOPUS_ID]["excerpts"] == [EXCERPT]
    assert record["report"]["summary"] == "Arms!"
    check = record["evidence_check"]
    assert (check["verified"], check["excerpt_only"], check["rejected"]) == (1, 0, 1)
    assert check["accepted"][0]["status"] == "verified" and check["accepted"][0]["url"] == OCTOPUS_URL
    assert "not found" in check["rejected_discoveries"][0]["reason"]


def test_saved_sources_can_be_checked_again():
    # The saved text is the text the model saw, so the check can be repeated offline.
    trail = researched_trail()
    record = json.loads(save(trail).read_text(encoding="utf-8"))
    from questbunny_harness.evidence import quote_in

    assert quote_in(PAGE_TEXT, record["sources"][OCTOPUS_ID]["page_text"])


def test_failed_run_is_saved_without_a_report():
    record = json.loads(save(fake_trail(), outcome="error: Gemini timed out").read_text(encoding="utf-8"))
    assert (record["outcome"], record["report"], record["evidence_check"]) == ("error: Gemini timed out", None, None)
    assert record["trail"]["steps"] == []


def test_runs_in_the_same_second_get_separate_files():
    first, second = save(fake_trail()), save(fake_trail())
    assert first != second and second.name.endswith("_2.json")


def test_odd_task_text_makes_a_safe_file_name():
    path = save(fake_trail(), task="../../etc/passwd? <script> " + "x" * 100)
    assert path.parent == runs.RUNS_DIR
    slug = ("etc-passwd-script-" + "x" * 100)[: runs.MAX_SLUG_CHARS]
    assert path.name == f"2026-12-28_093005_{slug}.json"


def test_task_with_no_letters_still_gets_a_name():
    assert save(fake_trail(), task="???").name == "2026-12-28_093005_run.json"


def test_non_english_text_is_kept_readable():
    path = save(fake_trail(), task="Phares bretons et légendes")
    assert "légendes" in path.read_text(encoding="utf-8")
