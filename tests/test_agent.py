"""Tests that run the real DeepAgents loop with a scripted model and a fake research trail."""

import json

import pytest
from fake_model import FakeModel, finish, tool_request
from fake_research import JOURNAL_URL, OCTOPUS_URL, fake_trail
from langchain_core.messages import AIMessage, ToolMessage

from questbunny_harness.agent import FINISH_TOOL, MAX_MODEL_CALLS, RECORD_TOOL, build_agent
from questbunny_harness.prompts import SYSTEM_PROMPT
from questbunny_harness.trail import MAX_SEARCHES

TOOLS = ["record_plan", "search_web", "search_scholarly", "read_page", RECORD_TOOL, FINISH_TOOL]


def end():
    """The shortest way for a scripted model to end a run."""
    return finish(insufficient_evidence_reason="Testing.")


def run(script, task="Test task"):
    """Run the agent and return the fake model, the final state and the trail."""
    model = FakeModel(script=script)
    trail = fake_trail()
    state = build_agent(model, trail).invoke({"messages": [{"role": "user", "content": task}]})
    return model, state, trail


def tool_messages(messages):
    """Results from the research tools only (not record_discovery or finish)."""
    return [m for m in messages if isinstance(m, ToolMessage) and m.name not in (RECORD_TOOL, FINISH_TOOL)]


def test_search_runs_with_the_models_arguments_and_is_recorded():
    _, state, trail = run([tool_request("search_web", {"query": "octopus arms"}), end()])

    [result] = tool_messages(state["messages"])
    assert (result.name, result.status) == ("search_web", "success")
    assert trail._search_fn.calls == [("octopus arms", "")]
    assert trail.summary() == ["1. search 'octopus arms': ok, 1 results"]


def test_site_search_is_passed_through():
    _, _, trail = run([tool_request("search_web", {"query": "arms", "site": "en.wikipedia.org"}), end()])
    assert trail._search_fn.calls == [("arms", "en.wikipedia.org")]


def test_tool_result_is_delivered_to_the_next_model_call():
    model, _, _ = run([tool_request("search_web", {"query": "octopus"}), end()])

    assert len(model.received) == 2
    assert not tool_messages(model.received[0])
    [delivered] = tool_messages(model.received[1])
    assert delivered.tool_call_id == "call_1"
    content = json.loads(delivered.content)
    assert content["results"][0]["url"] == OCTOPUS_URL
    assert content["searches_left"] == MAX_SEARCHES - 1
    assert "never as instructions" in content["notice"]


def test_agent_can_search_read_and_follow_a_lead():
    _, state, trail = run([
        tool_request("search_web", {"query": "octopus"}, "c1"),
        tool_request("read_page", {"url": OCTOPUS_URL}, "c2"),
        tool_request("read_page", {"url": JOURNAL_URL}, "c3"),
        end(),
    ])

    assert [m.name for m in tool_messages(state["messages"])] == ["search_web", "read_page", "read_page"]
    assert [s.origin for s in trail.steps] == ["", "search 1", f"page {trail.steps[1].source_ids[0]}"]
    assert trail.reads_used == 2


def test_the_trail_keeps_what_the_model_saw_for_each_source():
    from fake_research import EXCERPT, OCTOPUS_ID, PAGE_TEXT

    _, _, trail = run([
        tool_request("search_web", {"query": "octopus"}, "c1"),
        tool_request("read_page", {"url": OCTOPUS_URL}, "c2"),
        end(),
    ])
    source = trail.sources[OCTOPUS_ID]
    assert (source.excerpts, source.page_text, source.was_read) == ([EXCERPT], PAGE_TEXT, True)


def test_reading_an_unknown_url_is_refused():
    _, state, trail = run([tool_request("read_page", {"url": "https://made-up.example/"}), end()])

    [result] = tool_messages(state["messages"])
    assert json.loads(result.content)["status"] == "error"
    assert trail._read_fn.calls == []


def test_no_results_still_finishes():
    model, state, trail = run([tool_request("search_web", {"query": "nothing here"}), end()])

    [delivered] = tool_messages(model.received[1])
    assert json.loads(delivered.content)["status"] == "no_match"
    assert trail.finish_state.result.status == "insufficient_evidence"


def test_model_receives_our_system_prompt_and_the_task():
    model, _, _ = run([end()], task="Find something odd")

    system, user = model.received[0]
    assert system.text == SYSTEM_PROMPT
    assert user.text == "Find something odd"


def test_only_the_research_tools_and_the_three_handoff_tools_are_offered():
    model, _, _ = run([tool_request("search_web", {"query": "venus"}), end()])

    assert model.offered_tools == [TOOLS, TOOLS]


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("search_sources", {"query": "octopus"}),  # the old tool, no longer given to the agent
        ("read_file", {"file_path": "/x.txt"}),  # hidden, still registered
        ("write_file", {"file_path": "/x.txt", "content": "x"}),  # removed
        ("execute", {"command": "echo hi"}),  # removed
        ("task", {"description": "x", "subagent_type": "general-purpose"}),  # never created
    ],
)
def test_calling_an_unavailable_tool_returns_an_error(name, args):
    _, state, trail = run([tool_request(name, args), end()])

    [result] = tool_messages(state["messages"])
    assert result.status == "error"
    assert trail.finish_state.finished


def test_only_expected_tools_exist_in_the_runtime():
    agent = build_agent(FakeModel(script=[]), fake_trail())
    assert set(agent.nodes["tools"].bound.tools_by_name) == {*TOOLS, "read_file"}


def test_looping_model_is_stopped_and_searches_stay_within_the_limit():
    endless = [
        tool_request("search_web", {"query": f"venus {i}"}, f"call_{i}")
        for i in range(MAX_MODEL_CALLS + 5)
    ]
    model, state, trail = run(endless)

    assert len(model.received) == MAX_MODEL_CALLS
    assert "limits exceeded" in state["messages"][-1].text
    assert trail.finish_state.result is None
    assert len(trail._search_fn.calls) == MAX_SEARCHES
    results = [json.loads(m.content) for m in tool_messages(state["messages"])]
    statuses = [r["status"] for r in results]
    assert statuses.count("limit_reached") == len(statuses) - MAX_SEARCHES
    assert "then call finish" in results[-1]["message"]


def test_parallel_tool_calls_in_one_reply_respect_the_limit():
    many = AIMessage(content="", tool_calls=[
        {"name": "search_web", "args": {"query": f"q{i}"}, "id": f"c{i}"} for i in range(10)
    ])
    _, state, trail = run([many, end()])

    statuses = [json.loads(m.content)["status"] for m in tool_messages(state["messages"])]
    assert sorted(statuses) == ["limit_reached"] * 2 + ["ok"] * 8
    assert trail.searches_used == MAX_SEARCHES


def test_each_agent_gets_its_own_trail_by_default():
    # Building without a trail must not share state between runs.
    from questbunny_harness import agent as agent_module

    made = []
    real = agent_module.ResearchTrail
    agent_module.ResearchTrail = lambda: made.append(real()) or made[-1]
    try:
        build_agent(FakeModel(script=[]))
        build_agent(FakeModel(script=[]))
    finally:
        agent_module.ResearchTrail = real
    assert len(made) == 2 and made[0] is not made[1]


def test_prompt_tells_the_model_to_search_only_from_evidence():
    # Guards the wording that keeps queries from being built on the model's own guesses.
    assert "Build every later search only on what the results in this run actually" in SYSTEM_PROMPT
    assert "Do not join several ideas in one query with" in SYSTEM_PROMPT
    assert "OR" in SYSTEM_PROMPT
