"""Tests for the printed trace, using the real agent loop and a scripted model."""

import logging

import pytest
from fake_model import FakeModel, checked, finish, outline, record, section, tool_request
from fake_research import (
    EXCERPT, EXCERPT_FIELDS, OCTOPUS_ID, OCTOPUS_URL, PAGE_FIELDS, PAGE_TEXT, fake_trail,
)
from langchain_core.messages import AIMessage

from questbunny_harness import trace
from questbunny_harness.agent import MAX_MODEL_CALLS, build_agent
from questbunny_harness.trace import run_with_trace

SEARCH = tool_request("search_web", {"query": "octopus"}, "s")
READ = tool_request("read_page", {"url": OCTOPUS_URL}, "r")
UNCERTAIN = ["The neuron count comes from a search excerpt."]


def valid_finish(**fields):
    return finish(outline(section("s1", "D1"), section("s2", "D2", depends_on=["s1"]), uncertainties=UNCERTAIN, **fields))


FULL_RUN = [
    SEARCH, READ,
    record(OCTOPUS_ID, PAGE_TEXT, "d1", **PAGE_FIELDS),
    record(OCTOPUS_ID, EXCERPT, "d2", **EXCERPT_FIELDS),
    valid_finish(),
    checked(valid_finish()),
]


def end():
    return finish(insufficient_evidence_reason="Testing.")


def run(script, capsys):
    trail = fake_trail()
    result = run_with_trace(build_agent(FakeModel(script=script), trail), "Test task", trail)
    return result, capsys.readouterr().out


def test_steps_are_shown_in_order(capsys):
    result, output = run(FULL_RUN, capsys)

    assert result.answered is True
    expected = [
        "=== TASK ===\nTest task",
        "=== MODEL requests search_web (",
        'arguments: {"query": "octopus"}',
        "=== TOOL RESULT from search_web (",
        "https://en.wikipedia.org/wiki/Octopus",
        "=== MODEL requests record_discovery (",
        '"status": "recorded"',
        "=== MODEL requests finish",
        '"status": "check_claims"',
        '"result_status": "complete"',
        "=== RESULT: COMPLETE (1 verified, 1 excerpt only, 0 rejected) ===",
        "=== RESEARCH TRAIL ===",
        "=== RUN SUMMARY ===",
    ]
    positions = [output.index(text) for text in expected]
    assert positions == sorted(positions)


def test_result_shows_outline_discoveries_evidence_and_limits(capsys):
    _, output = run(FULL_RUN, capsys)
    section_text = output.split("=== RESULT: COMPLETE")[1].split("=== RESEARCH TRAIL")[0]

    assert "subject: How octopuses think" in section_text and "opening: s1" in section_text
    assert "1. [s1] story: Purpose of s1.\n   uses D1" in section_text
    assert "2. [s2] story: Purpose of s2.\n   uses D2, after s1" in section_text
    assert "D1. Arms act alone\n   evidence: verified in a page that was read" in section_text
    assert "D2. Neurons in the arms\n   evidence: search excerpt only" in section_text
    assert f"source:   Octopus - Wikipedia - {OCTOPUS_URL} ({OCTOPUS_ID})" in section_text
    assert f'quote:    "{PAGE_TEXT}"' in section_text
    assert section_text.count("wording:  compared with the source by the model, kept") == 2
    assert "takeaway: Octopus minds are spread out." in section_text
    assert f"uncertain: {UNCERTAIN[0]}" in section_text
    assert "Limitations:\n- Section 's2' rests only on evidence found in search excerpts" in section_text


def test_rejected_proposals_are_shown_with_the_reason(capsys):
    bad = record(OCTOPUS_ID, "a quote that is nowhere in any source text", "bad", headline="Made up")
    _, output = run([SEARCH, bad, end()], capsys)

    assert "=== RESULT: INSUFFICIENT_EVIDENCE (0 verified, 0 excerpt only, 1 rejected) ===" in output
    assert "Rejected proposals:\n- Made up (" in output and "was not found in its search excerpts" in output


def test_private_reasoning_is_never_shown(capsys):
    reasoning = [
        {"type": "thinking", "thinking": "SECRET-ONE"},
        {"type": "reasoning", "reasoning": "SECRET-TWO"},
    ]
    request = tool_request("search_web", {"query": "venus"})
    request.content = reasoning
    last = end()
    last.content = [*reasoning, {"type": "text", "text": "Visible note"}]

    _, output = run([request, last], capsys)

    assert "Visible note" in output
    assert "SECRET" not in output


def test_tool_error_is_labelled(capsys):
    _, output = run([tool_request("read_file", {"file_path": "/x"}), end()], capsys)
    assert "=== TOOL ERROR from read_file (" in output


def test_call_limit_is_shown_as_stopped_and_gives_a_partial_result(capsys):
    script = [tool_request("search_web", {"query": "venus"}, f"call_{i}") for i in range(MAX_MODEL_CALLS)]
    result, output = run(script, capsys)

    assert result.answered is False and result.result.status == "partial"
    assert "=== STOPPED ===" in output
    assert "=== RESULT: PARTIAL (0 verified, 0 excerpt only, 0 rejected) ===" in output
    assert "The run ended before the model called finish" in output


def test_partial_result_keeps_valid_discoveries_when_the_limit_is_hit(capsys):
    script = [SEARCH, READ, record(OCTOPUS_ID, PAGE_TEXT, "d1", **PAGE_FIELDS)]
    script += [tool_request("search_web", {"query": f"venus {i}"}, f"c{i}") for i in range(MAX_MODEL_CALLS)]
    result, output = run(script, capsys)

    assert [d.id for d in result.result.discoveries] == ["D1"]
    assert "D1. Arms act alone" in output.split("=== RESULT: PARTIAL")[1]


def test_empty_reply_is_not_counted_as_an_answer(capsys):
    result, output = run([AIMessage("")], capsys)
    assert result.answered is False
    assert "(the model returned no text)" in output


def test_long_results_are_shortened(capsys, monkeypatch):
    monkeypatch.setattr(trace, "MAX_RESULT_CHARS", 50)
    _, output = run([SEARCH, end()], capsys)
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
    model = SlowModel(script=[SEARCH, end()], clock=clock, seconds=[2.5, 4.0])

    result = run_with_trace(build_agent(model, fake_trail()), "Test task")
    output = capsys.readouterr().out

    assert result.result is None  # no trail was given, so there is no application state to build a result from
    assert result.stats.total_seconds == 6.5
    assert "=== MODEL requests search_web (2.5 s) ===" in output
    assert "=== TOOL RESULT from search_web (0.0 s) ===" in output
    assert "=== MODEL requests finish (4.0 s) ===" in output
    assert (
        "=== RUN SUMMARY ===\n"
        "total time:  6.5 s\n"
        "model calls: 2 (6.5 s)\n"
        "tool calls:  2 (0.0 s)\n"  # the search and the finish
        "retries:     0"
    ) in output


def test_direct_finish_has_no_tool_time(capsys):
    _, output = run([end()], capsys)
    assert "model calls: 1 (" in output
    assert "tool calls:  1 (" in output  # the finish call itself


class FailingModel(FakeModel):
    def _generate(self, *args, **kwargs):
        raise RuntimeError("network down")


def test_summary_is_printed_even_when_the_run_fails(capsys):
    with pytest.raises(RuntimeError, match="network down"):
        run_with_trace(build_agent(FailingModel(script=[]), fake_trail()), "Test task")
    assert "=== RUN SUMMARY ===" in capsys.readouterr().out


class FailsOnTheLastCall(FakeModel):
    """Answers the scripted calls, then fails, like Gemini going down mid-run."""

    def _generate(self, *args, **kwargs):
        if len(self.received) >= len(self.script):
            raise RuntimeError("Gemini unavailable")
        return super()._generate(*args, **kwargs)


def test_a_failure_mid_run_still_prints_the_valid_discoveries_found_so_far(capsys):
    trail = fake_trail()
    model = FailsOnTheLastCall(script=[SEARCH, READ, record(OCTOPUS_ID, PAGE_TEXT, "d1", **PAGE_FIELDS)])

    with pytest.raises(RuntimeError, match="Gemini unavailable"):
        run_with_trace(build_agent(model, trail), "Test task", trail)

    output = capsys.readouterr().out
    assert "=== RESULT: PARTIAL (1 verified, 0 excerpt only, 0 rejected) ===" in output
    assert "interrupted by an error before the model called finish" in output
    assert "D1. Arms act alone" in output
    assert trail.finish_state.result is None  # the run itself was not finished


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

    trail = fake_trail()
    run_with_trace(build_agent(RetryLoggingModel(script=[end()]), trail), "Task", trail)
    output = capsys.readouterr().out

    assert (
        "=== RETRY ===\nGemini request failed (ServerError: 503 UNAVAILABLE. "
        "key=[REDACTED]). Trying again in 1.23 seconds."
    ) in output
    assert "retries:     1" in output
    assert "secret-key-123" not in output


def test_retry_listener_is_removed_after_the_run(capsys):
    logger = logging.getLogger(trace.GEMINI_RETRY_LOGGER)
    before = (list(logger.handlers), logger.level)
    run([end()], capsys)
    assert (list(logger.handlers), logger.level) == before


def test_unexpected_retry_message_is_shown_as_is():
    assert trace._describe_retry("Something else happened") == "Something else happened"


def test_research_trail_is_printed_after_the_result_and_before_the_summary(capsys):
    _, output = run([SEARCH, READ, end()], capsys)
    assert output.index("=== RESULT:") < output.index("=== RESEARCH TRAIL ===") < output.index("=== RUN SUMMARY")
    trail_section = output.split("=== RESEARCH TRAIL ===")[1].split("=== RUN SUMMARY")[0]
    assert "1. search 'octopus': ok, 1 results" in trail_section
    assert f"2. read {OCTOPUS_URL} (from search 1)" in trail_section
    assert "searches used: 1 of 8, page reads used: 1 of 6, leads known: 2" in trail_section


def test_empty_trail_is_reported(capsys):
    _, output = run([end()], capsys)
    assert "=== RESEARCH TRAIL ===\n(no searches or page reads)" in output


def test_trail_is_printed_even_when_the_run_fails(capsys):
    trail = fake_trail()
    with pytest.raises(RuntimeError):
        run_with_trace(build_agent(FailingModel(script=[]), trail), "Task", trail)
    assert "=== RESEARCH TRAIL ===" in capsys.readouterr().out


def test_stats_passed_in_are_filled_even_when_the_run_fails(capsys):
    stats = trace.RunStats()
    with pytest.raises(RuntimeError):
        run_with_trace(build_agent(FailingModel(script=[]), fake_trail()), "Task", stats=stats)
    assert stats.total_seconds >= 0 and stats.model_calls == 0


def test_the_task_is_recorded_on_the_trail_for_the_result(capsys):
    result, _ = run([end()], capsys)
    assert result.result.query == "Test task"


def test_degraded_result_is_labelled_with_its_validation_errors(capsys):
    bad = [finish(outline(section("s1", "D1"), section("s2", "D9")), call_id=f"f{n}") for n in range(3)]
    result, output = run([SEARCH, READ, record(OCTOPUS_ID, PAGE_TEXT, "d1", **PAGE_FIELDS),
                          record(OCTOPUS_ID, EXCERPT, "d2", **EXCERPT_FIELDS), *bad], capsys)

    assert result.result.status == "degraded" and result.answered is False
    assert "=== RESULT: DEGRADED (" in output
    assert "Validation errors:\n- Section 's2' refers to unknown discovery 'D9'" in output
