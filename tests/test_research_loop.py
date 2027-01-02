"""The research loop end to end: search, read, record discoveries with immediate checks, finish.

These use the real DeepAgents loop with a scripted model and a fake research trail.
They check that the application, not the model, decides what counts as evidence."""

import json

from fake_model import FakeModel, checked, finish, outline, record, section, tool_request
from fake_research import EXCERPT, EXCERPT_FIELDS, OCTOPUS_ID, OCTOPUS_URL, PAGE_FIELDS, PAGE_TEXT, fake_trail
from langchain_core.messages import AIMessage, ToolMessage

from questbunny_harness.agent import FINISH_TOOL, MAX_MODEL_CALLS, RECORD_TOOL, build_agent
from questbunny_harness.trail import ResearchTrail

SEARCH = tool_request("search_web", {"query": "octopus"}, "s")
READ = tool_request("read_page", {"url": OCTOPUS_URL}, "r")
RECORD_PAGE = record(OCTOPUS_ID, PAGE_TEXT, "d1", **PAGE_FIELDS)
RECORD_EXCERPT = record(OCTOPUS_ID, EXCERPT, "d2", **EXCERPT_FIELDS)
# D2 rests on a search excerpt, so a valid outline must say what is uncertain.
UNCERTAIN = ["The neuron count comes from a search excerpt, not from a page that was read."]
VALID = finish(outline(section("s1", "D1"), section("s2", "D2", depends_on=["s1"]), uncertainties=UNCERTAIN))
CHECKED = checked(VALID)  # the same outline again, once its claims were compared with the sources


def run(script, trail=None):
    model = FakeModel(script=script)
    trail = trail or fake_trail()
    state = build_agent(model, trail).invoke({"messages": [{"role": "user", "content": "octopus"}]})
    return model, state, trail


def results_of(model, name):
    """Every reply the model received from one tool, in order, as parsed JSON (or text)."""
    seen = []
    for messages in model.received:
        for m in messages:
            if isinstance(m, ToolMessage) and m.name == name and m.tool_call_id not in [s[0] for s in seen]:
                try:
                    seen.append((m.tool_call_id, json.loads(m.content)))
                except json.JSONDecodeError:
                    seen.append((m.tool_call_id, m.text))
    return [content for _, content in seen]


def test_full_run_ends_with_a_complete_result_and_no_extra_model_call():
    model, state, trail = run([SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, VALID, CHECKED])

    result = trail.finish_state.result
    assert result.status == "complete"
    assert any("Section 's2' rests only on evidence found in search excerpts" in text for text in result.limitations)
    assert [(d.id, d.evidence_status) for d in result.discoveries] == [("D1", "verified"), ("D2", "excerpt_only")]
    assert [s.id for s in result.outline.sections] == ["s1", "s2"]
    # One model call per scripted message: nothing is spent after finish is accepted.
    assert len(model.received) == 6
    assert state["messages"][-1].name == FINISH_TOOL


def test_the_model_must_call_a_tool_on_every_turn():
    model, _, _ = run([SEARCH, end_now()])
    assert model.tool_choices == ["any", "any"]


def end_now():
    return finish(insufficient_evidence_reason="Testing.")


def test_the_model_sees_validation_failures_at_once_and_can_fix_them():
    bad = record(OCTOPUS_ID, "an invented quote that appears in no source at all", "bad", **PAGE_FIELDS)
    model, _, trail = run([SEARCH, bad, READ, RECORD_PAGE, RECORD_EXCERPT, VALID, CHECKED])

    [rejected, recorded_1, recorded_2] = results_of(model, RECORD_TOOL)
    assert rejected["status"] == "rejected" and "was not found" in rejected["reason"]
    assert recorded_1["discovery_id"] == "D1"  # the rejected proposal used no ID
    assert recorded_2["discovery_id"] == "D2"
    assert [item.reason for item in trail.discoveries.rejected] == [rejected["reason"]]
    assert trail.finish_state.result.status == "complete"


def test_excerpt_only_discovery_becomes_verified_after_the_page_is_read():
    # The model records from the excerpt first, as the tool tells it how to upgrade it by reading.
    model, _, trail = run([SEARCH, RECORD_EXCERPT_FIRST(), tool_request("read_page", {"url": OCTOPUS_URL}, "r"), end_now()],
                          trail=trail_whose_page_contains_the_excerpt())

    [recorded] = results_of(model, RECORD_TOOL)
    assert (recorded["evidence"], "read the page" in recorded["message"].lower()) == ("excerpt_only", True)
    assert [d.status for d in trail.discoveries.accepted] == ["verified"]
    assert trail.finish_state.result.discoveries[0].evidence_status == "verified"


def RECORD_EXCERPT_FIRST():
    return record(OCTOPUS_ID, EXCERPT, "d1", **EXCERPT_FIELDS)


def trail_whose_page_contains_the_excerpt():
    trail = fake_trail()
    original = trail._read_fn

    def read(url, known_urls=None):
        result = original(url, known_urls)
        result["text"] = f"Full article. {EXCERPT} More of the article follows."
        return result

    trail._read_fn = read
    return trail


def test_invalid_outline_is_corrected_inside_the_same_run():
    invalid = finish(outline(section("s1", "D1"), section("s2", "D9")), call_id="f1")
    model, _, trail = run([SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, invalid, VALID, CHECKED])

    first, second = results_of(model, FINISH_TOOL)[0], trail.finish_state.result
    assert first["status"] == "invalid" and first["corrections_left"] == 2
    assert "unknown discovery 'D9'" in first["errors"][0]
    assert second.status == "complete"


def test_outline_failing_every_correction_is_degraded_and_the_run_stops():
    bad = [finish(outline(section("s1", "D1"), section("s2", "D9")), call_id=f"f{n}") for n in range(5)]
    model, _, trail = run([SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, *bad])

    result = trail.finish_state.result
    assert result.status == "degraded"
    assert result.validation_errors and result.outline is not None
    assert len(model.received) == 4 + 3  # the third failed finish ends the run; the other two are never used


def test_run_with_no_evidence_can_end_honestly():
    model, _, trail = run([SEARCH, end_now()])
    result = trail.finish_state.result
    assert (result.status, result.discoveries, result.outline) == ("insufficient_evidence", [], None)


def test_schema_errors_in_tool_arguments_reach_the_model_and_nothing_is_stored():
    bad_kind = tool_request(RECORD_TOOL, {**dict(headline="Arms", claim="A claim about arms.", why_interesting="It is odd.",
                                                  kind="gossip", source_id=OCTOPUS_ID, evidence_quote=PAGE_TEXT)}, "bad")
    model, state, trail = run([SEARCH, bad_kind, end_now()])

    error = next(m for m in state["messages"] if isinstance(m, ToolMessage) and m.name == RECORD_TOOL)
    assert error.status == "error" and "kind" in error.text
    assert trail.discoveries.accepted == [] and trail.discoveries.rejected == []


def test_run_cut_off_by_the_call_limit_keeps_its_valid_discoveries():
    searches = [tool_request("search_web", {"query": f"venus {i}"}, f"c{i}") for i in range(MAX_MODEL_CALLS)]
    model, state, trail = run([SEARCH, READ, RECORD_PAGE, *searches])

    assert trail.finish_state.result is None  # the model never finished
    partial = trail.finish_state.partial("Stopped by the call limit.")
    assert partial.status == "partial" and [d.id for d in partial.discoveries] == ["D1"]


def test_a_finish_in_the_same_reply_as_a_record_is_deferred_to_the_next_turn():
    late = record(OCTOPUS_ID, "The arms can act with some independence", claim="Arms have some independence.").tool_calls[0]["args"]
    final = outline(section("s1", "D1"), section("s2", "D2", depends_on=["s1"]), uncertainties=UNCERTAIN)
    both = AIMessage(content="", tool_calls=[
        {"name": FINISH_TOOL, "args": final, "id": "f"},
        {"name": RECORD_TOOL, "args": late, "id": "late"},
    ])
    again = AIMessage(content="", tool_calls=[{"name": FINISH_TOOL, "args": final, "id": "f2"}])
    model, state, trail = run([SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, both, again, checked(again)])

    result = trail.finish_state.result
    assert result.status == "complete"
    assert {"D1", "D2"} <= {d.id for d in result.discoveries}
    assert len(model.received) == 7  # none after the finish was accepted
    assert trail.finish_state.failures == 0  # the deferred finish was never validated early


# --- Budget behaviour inside the loop ---


def budget_trail(**limits):
    from questbunny_harness.budget import Budget, Limits

    clock = type("Clock", (), {"now": 0.0, "__call__": lambda self: self.now})()
    budget = Budget(Limits(**limits), clock=clock)
    return fake_trail(budget=budget), clock


def other_search(n):
    return tool_request("search_web", {"query": f"octopus topic{n} unique{n}"}, f"s{n}")


def test_near_the_call_limit_only_record_and_finish_are_offered_with_a_notice():
    trail, _ = budget_trail(max_model_calls=6, reserve_calls=3)
    script = [SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, VALID, CHECKED]
    model, _, trail = run(script, trail)

    offered = model.offered_tools
    assert "search_web" in offered[0] and "search_web" in offered[2]
    assert all(set(names) <= {RECORD_TOOL, FINISH_TOOL} for names in offered[3:]) and offered[3]
    # the notice reaches the model only from the wrap-up turn
    assert "is nearly used up" not in str(model.received[2][0].content)
    assert "is nearly used up" in str(model.received[3][0].content)
    assert trail.budget.wrap_up and "model-call budget" in trail.budget.wrap_up
    assert trail.finish_state.result.status == "complete"
    assert any("ended early" in text for text in trail.finish_state.result.limitations)


def test_a_run_past_its_time_limit_stops_with_a_partial_result_that_keeps_discoveries():
    trail, clock = budget_trail(max_seconds=300.0, reserve_seconds=60.0)

    class Slow(FakeModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            clock.now += 400  # each call takes longer than the whole budget
            return super()._generate(messages, stop, run_manager, **kwargs)

    model = Slow(script=[SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, VALID, CHECKED])
    state = build_agent(model, trail).invoke({"messages": [{"role": "user", "content": "octopus"}]})

    assert len(model.received) == 1  # stopped before a second call
    assert trail.budget.stopped and "time limit" in trail.budget.stopped
    assert state["messages"][-1].additional_kwargs.get("budget_stop") is True
    assert trail.finish_state.result is None
    assert trail.finish_state.partial(trail.budget.exhausted_reason()).status == "partial"


def test_token_usage_is_counted_from_the_models_replies():
    trail, _ = budget_trail()
    replies = [SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, VALID, CHECKED]
    for reply in replies:
        reply.usage_metadata = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    _, _, trail = run(replies, trail)
    assert (trail.budget.input_tokens, trail.budget.output_tokens) == (600, 60)
    assert trail.budget.snapshot()["input_tokens"] == 600


def test_runs_without_a_budget_argument_use_the_default_limits():
    trail = fake_trail()
    assert trail.budget.limits.max_model_calls == MAX_MODEL_CALLS == 20
