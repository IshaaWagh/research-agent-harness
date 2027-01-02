"""Tests for saving runs to JSON files."""

import json
from datetime import datetime, timezone

from fake_model import discovery, finish, outline, section
from fake_research import EXCERPT, EXCERPT_FIELDS, OCTOPUS_ID, OCTOPUS_URL, PAGE_FIELDS, PAGE_TEXT, fake_trail

from questbunny_harness import runs
from questbunny_harness.finish import FinishArgs
from questbunny_harness.schemas import Discovery

NOW = datetime(2026, 12, 28, 9, 30, 5, tzinfo=timezone.utc)


def researched_trail():
    trail = fake_trail()
    trail.task = "Find odd octopus facts!"
    trail.search("octopus")
    trail.read(OCTOPUS_URL)
    return trail


def with_discoveries(trail):
    trail.discoveries.propose(Discovery(**discovery(OCTOPUS_ID, PAGE_TEXT, **PAGE_FIELDS)))
    trail.discoveries.propose(Discovery(**discovery(OCTOPUS_ID, EXCERPT, **EXCERPT_FIELDS)))
    trail.discoveries.propose(Discovery(**discovery(OCTOPUS_ID, "these words were never in any source text", headline="Made up")))
    return trail


def finish_run(trail, **first_check):
    args = outline(section("s1", "D1"), section("s2", "D2", depends_on=["s1"]), uncertainties=["Excerpt only."])
    trail.finish_state.submit(FinishArgs(**args))  # answered with the claim check
    checks = [{"discovery_id": "D1", **first_check}, {"discovery_id": "D2"}]
    trail.finish_state.submit(FinishArgs(**args, claim_checks=checks))


def save(trail, result=None, outcome="complete", now=NOW, task="Find odd octopus facts!"):
    return runs.save_run(task=task, model="google_genai:test", outcome=outcome, trail=trail,
                         result=result, stats={"model_calls": 3}, now=now)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_run_is_saved_with_everything_needed_to_recheck_it():
    trail = with_discoveries(researched_trail())
    finish_run(trail)

    path = save(trail, trail.finish_state.result)

    assert path == runs.RUNS_DIR / "2026-12-28_093005_find-odd-octopus-facts.json"
    record = load(path)
    assert record["task"] == "Find odd octopus facts!"
    assert (record["model"], record["outcome"]) == ("google_genai:test", "complete")
    assert record["finished_at"] == "2026-12-28T09:30:05+00:00"
    assert record["stats"] == {"model_calls": 3}
    assert [s["kind"] for s in record["trail"]["steps"]] == ["search", "read"]
    assert record["sources"][OCTOPUS_ID]["page_text"] == PAGE_TEXT
    assert record["sources"][OCTOPUS_ID]["excerpts"] == [EXCERPT]


def test_every_proposed_discovery_is_saved_with_its_status_or_rejection_reason():
    trail = with_discoveries(researched_trail())

    saved = load(save(trail))["discoveries"]

    assert [(d["id"], d["status"], d["headline"]) for d in saved["accepted"]] == [
        ("D1", "verified", "Arms act alone"), ("D2", "excerpt_only", "Neurons in the arms")]
    assert saved["accepted"][0]["url"] == OCTOPUS_URL and "evidence_quote" in saved["accepted"][0]
    [rejected] = saved["rejected"]
    assert rejected["headline"] == "Made up" and "was not found" in rejected["reason"]


def test_the_result_is_saved_in_the_camelcase_contract():
    trail = with_discoveries(researched_trail())
    finish_run(trail)

    result = load(save(trail, trail.finish_state.result))["result"]

    assert result["status"] == "complete"
    assert result["outline"]["openingSectionId"] == "s1"
    assert result["outline"]["sections"][1]["dependsOn"] == ["s1"]
    assert [d["evidenceStatus"] for d in result["discoveries"]] == ["verified", "excerpt_only"]
    assert result["unusedDiscoveryIds"] == []


def test_a_failed_run_saves_its_best_partial_result():
    trail = with_discoveries(researched_trail())
    partial = trail.finish_state.partial("The run failed: error: Gemini timed out")

    record = load(save(trail, partial, outcome="error: Gemini timed out"))

    assert record["outcome"] == "error: Gemini timed out"
    assert record["result"]["status"] == "partial" and record["result"]["outline"] is None
    assert [d["id"] for d in record["result"]["discoveries"]] == ["D1", "D2"]
    assert record["result"]["limitations"][0].startswith("The run failed")


def test_a_run_with_no_result_at_all_still_saves():
    record = load(save(fake_trail(), outcome="error: rate limit reached"))
    assert record["result"] is None and record["trail"]["steps"] == []
    assert record["discoveries"] == {"accepted": [], "rejected": []}


def test_saved_sources_can_be_checked_again():
    # The saved text is the text the model saw, so the check can be repeated offline.
    from questbunny_harness.evidence import quote_in

    record = load(save(researched_trail()))
    assert quote_in(PAGE_TEXT, record["sources"][OCTOPUS_ID]["page_text"])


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


def test_a_corrected_claim_is_saved_with_its_first_wording():
    trail = with_discoveries(researched_trail())
    before = trail.discoveries.accepted[0].discovery.claim
    finish_run(trail, problem="Too strong.", claim="Arms may act with some independence.")
    record = load(save(trail, trail.finish_state.result))

    first, second = record["discoveries"]["accepted"]
    assert first["claim"] == "Arms may act with some independence." and first["original"]["claim"] == before
    assert (first["claim_check"], first["claim_problem"]) == ("corrected", "Too strong.")
    assert (second["claim_check"], second["original"]) == ("kept", None)
    assert [d["claimCheck"] for d in record["result"]["discoveries"]] == ["corrected", "kept"]
