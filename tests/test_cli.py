"""Tests for the command line. The agent is always built with a fake model."""

import pytest
from fake_model import FakeModel, tool_request
from fake_research import fake_trail
from langchain_core.exceptions import ModelError, ModelRateLimitError
from langchain_core.messages import AIMessage

from questbunny_harness import __main__ as cli
from questbunny_harness.agent import build_agent
from questbunny_harness.config import DEFAULT_MODEL


def forbid_agent(*args):
    raise AssertionError("The agent must not be built")


def test_query_runs_the_agent_and_prints_the_trace(monkeypatch, capsys):
    models_requested = []
    fake = FakeModel(
        script=[tool_request("search_web", {"query": "octopus"}), AIMessage("Arms think.")]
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
    assert "Arms think." in output.split("=== FINAL ANSWER")[1]
    assert "fake-key" not in output
    assert trails[0].searches_used == 1
    assert "=== RESEARCH TRAIL ===" in output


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
    def failing_run(agent, task, trail):
        raise error

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: None)
    monkeypatch.setattr(cli, "run_with_trace", failing_run)

    assert cli.main(["anything"]) == 1
    assert message in capsys.readouterr().err


def test_missing_tavily_key_is_warned_about(monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: None)
    monkeypatch.setattr(cli, "run_with_trace", lambda agent, query, trail: True)
    assert cli.main(["x"]) == 0
    assert "TAVILY_API_KEY is not set" in capsys.readouterr().err


def test_no_warning_when_tavily_key_is_set(monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-fake")
    monkeypatch.setattr(cli, "build_agent", lambda model, trail: None)
    monkeypatch.setattr(cli, "run_with_trace", lambda agent, query, trail: True)
    assert cli.main(["x"]) == 0
    assert "TAVILY" not in capsys.readouterr().err
