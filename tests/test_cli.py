"""Tests for the command line. The agent is always built with a fake model."""

import json

import pytest
from fake_model import FakeModel, checked, finish, outline, plan, record, section, tool_request
from fake_research import EXCERPT, EXCERPT_FIELDS, OCTOPUS_ID, OCTOPUS_URL, PAGE_FIELDS, PAGE_TEXT, fake_trail
from langchain_core.exceptions import ModelError, ModelRateLimitError
from langchain_core.messages import AIMessage

from questbunny_harness import __main__ as cli
from questbunny_harness import runs
from questbunny_harness.agent import build_agent
from questbunny_harness.config import DEFAULT_MODEL
from questbunny_harness.schemas import ResearchResult
from questbunny_harness.trace import RunResult

FULL_RUN = [
    plan(),
    tool_request("search_web", {"query": "octopus"}, "s"),
    tool_request("read_page", {"url": OCTOPUS_URL}, "r"),
    record(OCTOPUS_ID, PAGE_TEXT, "d1", **PAGE_FIELDS),
    record(OCTOPUS_ID, EXCERPT, "d2", **EXCERPT_FIELDS),
    finish(outline(section("s1", "D1"), section("s2", "D2", depends_on=["s1"]), uncertainties=["Excerpt only."])),
]
FULL_RUN.append(checked(FULL_RUN[-1]))


def forbid_agent(*args):
    raise AssertionError("The agent must not be built")


def complete_run(agent, query, trail, stats):
    """Stands in for run_with_trace: a run that finished with a complete result."""
    result = ResearchResult(status="complete", query=query, outline=None, discoveries=[], sources=[],
                            unused_discovery_ids=[], validation_errors=[], limitations=[])
    return RunResult(result=result, stats=stats)


def saved_runs():
    return sorted(runs.RUNS_DIR.glob("*.json")) if runs.RUNS_DIR.exists() else []


def use_fake_agent(monkeypatch, script):
    fake = FakeModel(script=script)
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: build_agent(fake, trail))
    monkeypatch.setattr(cli, "ResearchTrail", fake_trail)
    return fake


def test_query_runs_the_agent_and_prints_the_trace(monkeypatch, capsys):
    models_requested = []
    fake = FakeModel(script=FULL_RUN)
    trails = []

    def build_with_fake(model, trail):
        models_requested.append(model)
        trails.append(trail)
        return build_agent(fake, trail)

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "build_agent", build_with_fake)
    monkeypatch.setattr(cli, "ResearchTrail", fake_trail)

    assert cli.main(["Surprise me about octopuses"]) == 0

    output = capsys.readouterr().out
    assert models_requested == [DEFAULT_MODEL]
    assert fake.received[0][-1].text == "Surprise me about octopuses"
    assert "=== RESULT: COMPLETE" in output
    assert "fake-key" not in output
    assert trails[0].searches_used == 1
    assert "=== RESEARCH TRAIL ===" in output
    assert trails[0].require_plan  # the command line always asks for a plan
    assert "tags:    octopus, animal minds" in output

    [saved] = saved_runs()
    assert f"Run saved to {saved}" in output
    record_ = json.loads(saved.read_text(encoding="utf-8"))
    assert (record_["task"], record_["model"], record_["outcome"]) == ("Surprise me about octopuses", DEFAULT_MODEL, "complete")
    assert record_["result"]["status"] == "complete" and record_["result"]["query"] == "Surprise me about octopuses"
    assert [d["status"] for d in record_["discoveries"]["accepted"]] == ["verified", "excerpt_only"]
    assert record_["stats"]["model_calls"] == 7
    assert "fake-key" not in saved.read_text(encoding="utf-8")


def test_missing_key_stops_before_the_agent_is_built(monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_agent", forbid_agent)

    assert cli.main(["anything"]) == 2
    assert "GOOGLE_API_KEY is not set" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["   "]])
def test_missing_query_shows_usage(monkeypatch, capsys, argv):
    monkeypatch.setattr(cli, "build_agent", forbid_agent)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    assert "usage:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ModelRateLimitError("quota"), "Rate limit reached"),
        (ModelError("bad key"), "The model request failed: bad key"),
    ],
)
def test_model_errors_are_reported_without_a_traceback(monkeypatch, capsys, error, message):
    def failing_run(agent, task, trail, stats):
        raise error

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: None)
    monkeypatch.setattr(cli, "run_with_trace", failing_run)

    assert cli.main(["anything"]) == 1
    assert message in capsys.readouterr().err
    # A failed run is still saved, with a partial result.
    [saved] = saved_runs()
    record_ = json.loads(saved.read_text(encoding="utf-8"))
    assert record_["outcome"].startswith("error:")
    assert record_["result"]["status"] == "partial"
    assert record_["result"]["limitations"][0].startswith("The run failed: error:")


class GeminiDownAtTheEnd(FakeModel):
    """Answers the scripted calls, then raises like a Gemini outage."""

    def _generate(self, *args, **kwargs):
        if len(self.received) >= len(self.script):
            raise ModelError("503 UNAVAILABLE")
        return super()._generate(*args, **kwargs)


def test_gemini_failing_mid_run_saves_the_valid_discoveries_found_so_far(monkeypatch, capsys):
    model = GeminiDownAtTheEnd(script=FULL_RUN[:4])  # plan, search, read, record D1; then the outage
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "build_agent", lambda m, trail: build_agent(model, trail))
    monkeypatch.setattr(cli, "ResearchTrail", fake_trail)

    assert cli.main(["octopus"]) == 1

    captured = capsys.readouterr()
    assert "The model request failed: 503 UNAVAILABLE" in captured.err
    assert "=== RESULT: PARTIAL (1 verified, 0 excerpt only, 0 rejected) ===" in captured.out
    [saved] = saved_runs()
    record_ = json.loads(saved.read_text(encoding="utf-8"))
    assert record_["outcome"].startswith("error: model request failed")
    assert [d["id"] for d in record_["result"]["discoveries"]] == ["D1"]
    assert record_["result"]["plan"]["searchIntent"]  # the plan survives the outage too
    assert record_["result"]["discoveries"][0]["evidenceStatus"] == "verified"


def test_missing_tavily_key_is_warned_about(monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: None)
    monkeypatch.setattr(cli, "run_with_trace", complete_run)
    assert cli.main(["x"]) == 0
    assert "TAVILY_API_KEY is not set" in capsys.readouterr().err


def test_no_warning_when_tavily_key_is_set(monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-fake")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: None)
    monkeypatch.setattr(cli, "run_with_trace", complete_run)
    assert cli.main(["x"]) == 0
    assert "TAVILY" not in capsys.readouterr().err


def test_run_without_finish_exits_with_1_and_is_saved_as_partial(monkeypatch, capsys):
    use_fake_agent(monkeypatch, [AIMessage("plain text, no tool call")])

    assert cli.main(["x"]) == 1
    assert "did not produce a complete result (status: partial)" in capsys.readouterr().err
    [saved] = saved_runs()
    record_ = json.loads(saved.read_text(encoding="utf-8"))
    assert (record_["outcome"], record_["result"]["status"]) == ("partial", "partial")


def test_insufficient_evidence_is_saved_and_is_not_an_error_message(monkeypatch, capsys):
    use_fake_agent(monkeypatch, [finish(insufficient_evidence_reason="Nothing solid turned up.")])

    assert cli.main(["x"]) == 1  # only a complete result exits 0
    captured = capsys.readouterr()
    assert "=== RESULT: INSUFFICIENT_EVIDENCE" in captured.out and "Nothing solid turned up." in captured.out
    assert json.loads(saved_runs()[0].read_text(encoding="utf-8"))["outcome"] == "insufficient_evidence"


def test_a_save_failure_is_a_warning_not_a_crash(monkeypatch, capsys):
    def broken_save(**kwargs):
        raise OSError("disk full")

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: None)
    monkeypatch.setattr(cli, "run_with_trace", complete_run)
    monkeypatch.setattr(cli, "save_run", broken_save)

    assert cli.main(["x"]) == 0
    assert "the run could not be saved (disk full)" in capsys.readouterr().err
