"""Tests for the printed trace, using the real agent loop and a scripted model."""

import logging

import pytest
from fake_model import FakeModel, discovery, report, tool_request
from fake_research import EXCERPT, OCTOPUS_ID, OCTOPUS_URL, PAGE_TEXT, fake_trail
from langchain_core.messages import AIMessage

from questbunny_harness import trace
from questbunny_harness.agent import MAX_MODEL_CALLS, build_agent
from questbunny_harness.trace import run_with_trace


def run(script, capsys):
    trail = fake_trail()
    result = run_with_trace(build_agent(FakeModel(script=script), trail), "Test task", trail)
    return result.answered, capsys.readouterr().out


def test_steps_are_shown_in_order(capsys):
    answered, output = run(
        [tool_request("search_web", {"query": "octopus"}), report(discovery(OCTOPUS_ID, EXCERPT), summary="Arms think.")],
        capsys,
    )

    assert answered is True
    expected = [
        "=== TASK ===\nTest task",
        "=== MODEL requests search_web (",
        'arguments: {"query": "octopus"}',
        "=== TOOL RESULT from search_web (",
        "https://en.wikipedia.org/wiki/Octopus",
        "=== MODEL hands in ResearchReport (",
        "1 discoveries",
        "=== DISCOVERIES (0 verified, 1 excerpt only, 0 rejected) ===",
        "Arms think.",
        "=== RESEARCH TRAIL ===",
        "=== RUN SUMMARY ===",
    ]
    positions = [output.index(text) for text in expected]
    assert positions == sorted(positions)


def test_private_reasoning_is_never_shown(capsys):
    reasoning = [
        {"type": "thinking", "thinking": "SECRET-ONE"},
        {"type": "reasoning", "reasoning": "SECRET-TWO"},
    ]
    request = tool_request("search_web", {"query": "venus"})
    request.content = reasoning
    answer = report(summary="Visible answer")
    answer.content = [*reasoning, {"type": "text", "text": "Visible note"}]

    _, output = run([request, answer], capsys)

    assert "Visible answer" in output and "Visible note" in output
    assert "SECRET" not in output


def test_tool_error_is_labelled(capsys):
    _, output = run([tool_request("read_file", {"file_path": "/x"}), report()], capsys)
    assert "=== TOOL ERROR from read_file (" in output


def test_call_limit_is_shown_as_stopped_not_as_an_answer(capsys):
    script = [
        tool_request("search_web", {"query": "venus"}, f"call_{i}")
        for i in range(MAX_MODEL_CALLS)
    ]
    answered, output = run(script, capsys)

    assert answered is False
    assert "=== STOPPED ===" in output
    assert "=== DISCOVERIES" not in output


def test_empty_reply_is_not_counted_as_an_answer(capsys):
    answered, output = run([AIMessage("")], capsys)
    assert answered is False
    assert "(the model returned no text)" in output


def test_long_results_are_shortened(capsys, monkeypatch):
    monkeypatch.setattr(trace, "MAX_RESULT_CHARS", 50)
    _, output = run([tool_request("search_web", {"query": "venus"}), report()], capsys)
    assert "shortened here" in output


class FakeClock:
    """A clock that only moves when told to."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class SlowModel(FakeModel):
    """Takes a set number of fake seconds for each reply."""

    clock: FakeClock
    seconds: list[float]

    def _generate(self, *args, **kwargs):
        self.clock.now += self.seconds[len(self.received)]
        return super()._generate(*args, **kwargs)


def test_each_step_and_the_summary_show_timings(capsys, monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(trace, "_clock", clock)
    model = SlowModel(
        script=[tool_request("search_web", {"query": "octopus"}), report()],
        clock=clock,
        seconds=[2.5, 4.0],
    )

    result = run_with_trace(build_agent(model, fake_trail()), "Test task")
    output = capsys.readouterr().out

    assert result.answered is True
    assert result.stats.total_seconds == 6.5
    assert "=== MODEL requests search_web (2.5 s) ===" in output
    assert "=== TOOL RESULT from search_web (0.0 s) ===" in output
    assert "=== MODEL hands in ResearchReport (4.0 s) ===" in output
    assert (
        "=== RUN SUMMARY ===\n"
        "total time:  6.5 s\n"
        "model calls: 2 (6.5 s)\n"
        "tool calls:  1 (0.0 s)\n"
        "retries:     0"
    ) in output


def test_direct_report_has_no_tool_time(capsys):
    _, output = run([report()], capsys)
    assert "model calls: 1 (" in output
    assert "tool calls:  0 (0.0 s)" in output


class FailingModel(FakeModel):
    def _generate(self, *args, **kwargs):
        raise RuntimeError("network down")


def test_summary_is_printed_even_when_the_run_fails(capsys):
    with pytest.raises(RuntimeError, match="network down"):
        run_with_trace(build_agent(FailingModel(script=[]), fake_trail()), "Test task")
    assert "=== RUN SUMMARY ===" in capsys.readouterr().out


class RetryLoggingModel(FakeModel):
    """Logs what the Gemini library logs before a retry, then answers."""

    def _generate(self, *args, **kwargs):
        logging.getLogger(trace.GEMINI_RETRY_LOGGER).info(
            "Retrying google.genai._api_client.BaseApiClient._request_once in 1.23 "
            "seconds as it raised ServerError: 503 UNAVAILABLE. key=secret-key-123."
        )
        return super()._generate(*args, **kwargs)


def test_retries_are_shown_counted_and_key_free(capsys, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-key-123")

    result = run_with_trace(build_agent(RetryLoggingModel(script=[report()]), fake_trail()), "Task")
    output = capsys.readouterr().out

    assert result.answered is True
    assert (
        "=== RETRY ===\nGemini request failed (ServerError: 503 UNAVAILABLE. "
        "key=[REDACTED]). Trying again in 1.23 seconds."
    ) in output
    assert "retries:     1" in output
    assert "secret-key-123" not in output


def test_retry_listener_is_removed_after_the_run(capsys):
    logger = logging.getLogger(trace.GEMINI_RETRY_LOGGER)
    before = (list(logger.handlers), logger.level)
    run([report()], capsys)
    assert (list(logger.handlers), logger.level) == before


def test_unexpected_retry_message_is_shown_as_is():
    assert trace._describe_retry("Something else happened") == "Something else happened"


def test_research_trail_is_printed_before_the_summary(capsys):
    _, output = run(
        [tool_request("search_web", {"query": "octopus"}, "c1"),
         tool_request("read_page", {"url": OCTOPUS_URL}, "c2"),
         report()],
        capsys,
    )
    trail_section = output.split("=== RESEARCH TRAIL ===")[1].split("=== RUN SUMMARY")[0]
    assert "1. search 'octopus': ok, 1 results" in trail_section
    assert f"2. read {OCTOPUS_URL} (from search 1)" in trail_section
    assert "searches used: 1 of 4, page reads used: 1 of 3, leads known: 2" in trail_section


def test_empty_trail_is_reported(capsys):
    _, output = run([report()], capsys)
    assert "=== RESEARCH TRAIL ===\n(no searches or page reads)" in output


def test_trail_is_printed_even_when_the_run_fails(capsys):
    trail = fake_trail()
    with pytest.raises(RuntimeError):
        run_with_trace(build_agent(FailingModel(script=[]), trail), "Task", trail)
    assert "=== RESEARCH TRAIL ===" in capsys.readouterr().out


def test_discoveries_are_printed_with_their_evidence_status(capsys):
    _, output = run(
        [tool_request("search_web", {"query": "octopus"}, "c1"),
         tool_request("read_page", {"url": OCTOPUS_URL}, "c2"),
         report(
             discovery(OCTOPUS_ID, PAGE_TEXT, headline="Arms act alone"),
             discovery(OCTOPUS_ID, EXCERPT, headline="Neurons in arms", claim="Most neurons are in the arms."),
             discovery("W000000", "words that nobody ever wrote anywhere at all", headline="Made up"),
         )],
        capsys,
    )
    section = output.split("=== DISCOVERIES (1 verified, 1 excerpt only, 1 rejected) ===")[1]
    section = section.split("=== RESEARCH TRAIL")[0]
    assert "1. Arms act alone\n   evidence: verified in a page that was read" in section
    assert "2. Neurons in arms\n   evidence: search excerpt only" in section
    assert f"   source:   Octopus - Wikipedia - {OCTOPUS_URL} ({OCTOPUS_ID})" in section
    assert f'   quote:    "{PAGE_TEXT}"' in section
    assert "Rejected:\n- Made up (W000000): Source 'W000000' did not come from any search result" in section


def test_report_format_error_is_shown(capsys):
    bad = report(discovery(OCTOPUS_ID, EXCERPT, kind="gossip"), call_id="bad")
    answered, output = run([bad, report()], capsys)
    assert answered is True
    assert "=== REPORT FORMAT ERROR ===" in output


def test_plain_text_reply_is_shown_but_is_not_an_answer(capsys):
    answered, output = run([AIMessage("Just text")], capsys)
    assert answered is False
    assert "=== MODEL (" in output and "Just text" in output
    assert "=== DISCOVERIES" not in output


def test_stats_passed_in_are_filled_even_when_the_run_fails(capsys):
    stats = trace.RunStats()
    with pytest.raises(RuntimeError):
        run_with_trace(build_agent(FailingModel(script=[]), fake_trail()), "Task", stats=stats)
    assert stats.total_seconds >= 0 and stats.model_calls == 0