"""Tests for the command line. The agent is always built with a fake model."""

import json

import pytest
from fake_model import FakeModel, discovery, report, tool_request
from fake_research import EXCERPT, OCTOPUS_ID, fake_trail
from langchain_core.exceptions import ModelError, ModelRateLimitError
from langchain_core.messages import AIMessage

from questbunny_harness import __main__ as cli
from questbunny_harness import runs
from questbunny_harness.schemas import ResearchReport
from questbunny_harness.trace import RunResult
from questbunny_harness.agent import build_agent
from questbunny_harness.config import DEFAULT_MODEL


def forbid_agent(*args):
    raise AssertionError("The agent must not be built")


def answered_run(agent, query, trail, stats):
    """Stands in for run_with_trace: a run that handed in an empty report."""
    return RunResult(report=ResearchReport(summary="ok", discoveries=[]), reviewed=None, stats=stats)


def saved_runs():
    return sorted(runs.RUNS_DIR.glob("*.json")) if runs.RUNS_DIR.exists() else []


def test_query_runs_the_agent_and_prints_the_trace(monkeypatch, capsys):
    models_requested = []
    fake = FakeModel(
        script=[
            tool_request("search_web", {"query": "octopus"}),
            report(discovery(OCTOPUS_ID, EXCERPT), summary="Arms think."),
        ]
    )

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
    assert "Arms think." in output.split("=== DISCOVERIES")[1]
    assert "fake-key" not in output
    assert trails[0].searches_used == 1
    assert "=== RESEARCH TRAIL ===" in output

    [saved] = saved_runs()
    assert f"Run saved to {saved}" in output
    record = json.loads(saved.read_text(encoding="utf-8"))
    assert (record["task"], record["model"], record["outcome"]) == ("Surprise me about octopuses", DEFAULT_MODEL, "answered")
    assert record["evidence_check"]["excerpt_only"] == 1
    assert record["stats"]["model_calls"] == 2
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
    # A failed run is still saved, with what was found before the error.
    [saved] = saved_runs()
    record = json.loads(saved.read_text(encoding="utf-8"))
    assert record["outcome"].startswith("error:") and record["report"] is None


def test_missing_tavily_key_is_warned_about(monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: None)
    monkeypatch.setattr(cli, "run_with_trace", answered_run)
    assert cli.main(["x"]) == 0
    assert "TAVILY_API_KEY is not set" in capsys.readouterr().err


def test_no_warning_when_tavily_key_is_set(monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-fake")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: None)
    monkeypatch.setattr(cli, "run_with_trace", answered_run)
    assert cli.main(["x"]) == 0
    assert "TAVILY" not in capsys.readouterr().err


def test_run_without_a_report_exits_with_1_and_is_saved(monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: build_agent(FakeModel(script=[AIMessage("text")]), trail))
    monkeypatch.setattr(cli, "ResearchTrail", fake_trail)

    assert cli.main(["x"]) == 1
    assert "ended without a research report" in capsys.readouterr().err
    [saved] = saved_runs()
    assert json.loads(saved.read_text(encoding="utf-8"))["outcome"] == "no_report"


def test_a_save_failure_is_a_warning_not_a_crash(monkeypatch, capsys):
    def broken_save(**kwargs):
        raise OSError("disk full")

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: None)
    monkeypatch.setattr(cli, "run_with_trace", answered_run)
    monkeypatch.setattr(cli, "save_run", broken_save)

    assert cli.main(["x"]) == 0
    assert "the run could not be saved (disk full)" in capsys.readouterr().err