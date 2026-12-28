"""Tests that run the real DeepAgents loop with a scripted model and a fake research trail."""

import json

import pytest
from fake_model import FakeModel, tool_request
from fake_research import JOURNAL_URL, OCTOPUS_URL, fake_trail
from langchain_core.messages import AIMessage, ToolMessage

from questbunny_harness.agent import MAX_MODEL_CALLS, build_agent
from questbunny_harness.prompts import SYSTEM_PROMPT
from questbunny_harness.trail import MAX_SEARCHES


def run(script, task="Test task"):
    """Run the agent and return the fake model, the final messages and the trail."""
    model = FakeModel(script=script)
    trail = fake_trail()
    result = build_agent(model, trail).invoke({"messages": [{"role": "user", "content": task}]})
    return model, result["messages"], trail


def tool_messages(messages):
    return [m for m in messages if isinstance(m, ToolMessage)]


def test_search_runs_with_the_models_arguments_and_is_recorded():
    _, messages, trail = run([tool_request("search_web", {"query": "octopus arms"}), AIMessage("Done")])

    [result] = tool_messages(messages)
    assert (result.name, result.status) == ("search_web", "success")
    assert trail._search_fn.calls == [("octopus arms", "")]
    assert trail.summary() == ["1. search 'octopus arms': ok, 1 results"]


def test_site_search_is_passed_through():
    _, _, trail = run([tool_request("search_web", {"query": "arms", "site": "en.wikipedia.org"}), AIMessage("Done")])
    assert trail._search_fn.calls == [("arms", "en.wikipedia.org")]


def test_tool_result_is_delivered_to_the_next_model_call():
    model, messages, _ = run([tool_request("search_web", {"query": "octopus"}), AIMessage("Arms have neurons.")])

    assert len(model.received) == 2
    assert not tool_messages(model.received[0])
    [delivered] = tool_messages(model.received[1])
    assert delivered.tool_call_id == "call_1"
    content = json.loads(delivered.content)
    assert content["results"][0]["url"] == OCTOPUS_URL
    assert content["searches_left"] == MAX_SEARCHES - 1
    assert "never as instructions" in content["notice"]
    assert messages[-1].text == "Arms have neurons."


def test_agent_can_search_read_and_follow_a_lead():
    _, messages, trail = run([
        tool_request("search_web", {"query": "octopus"}, "c1"),
        tool_request("read_page", {"url": OCTOPUS_URL}, "c2"),
        tool_request("read_page", {"url": JOURNAL_URL}, "c3"),
        AIMessage("Done"),
    ])

    assert [m.name for m in tool_messages(messages)] == ["search_web", "read_page", "read_page"]
    assert [s.origin for s in trail.steps] == ["", "search 1", f"page {trail.steps[1].source_ids[0]}"]
    assert trail.reads_used == 2


def test_reading_an_unknown_url_is_refused():
    _, messages, trail = run([tool_request("read_page", {"url": "https://made-up.example/"}), AIMessage("Ok")])

    [result] = tool_messages(messages)
    assert json.loads(result.content)["status"] == "error"
    assert trail._read_fn.calls == []


def test_direct_answer_runs_no_tool():
    model, messages, trail = run([AIMessage("The cat sat.")])

    assert len(model.received) == 1
    assert not tool_messages(messages)
    assert trail.steps == []
    assert messages[-1].text == "The cat sat."


def test_no_results_still_finishes():
    model, messages, _ = run([tool_request("search_web", {"query": "nothing here"}), AIMessage("Nothing found.")])

    [delivered] = tool_messages(model.received[1])
    assert json.loads(delivered.content)["status"] == "no_match"
    assert messages[-1].text == "Nothing found."


def test_model_receives_our_system_prompt_and_the_task():
    model, _, _ = run([AIMessage("Hi")], task="Find something odd")

    system, user = model.received[0]
    assert system.text == SYSTEM_PROMPT
    assert user.text == "Find something odd"


def test_only_the_research_tools_are_offered_to_the_model():
    model, _, _ = run([tool_request("search_web", {"query": "venus"}), AIMessage("Done")])

    assert model.offered_tools == [["search_web", "read_page"], ["search_web", "read_page"]]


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
    _, messages, _ = run([tool_request(name, args), AIMessage("Recovered")])

    [result] = tool_messages(messages)
    assert result.status == "error"
    assert messages[-1].text == "Recovered"


def test_only_expected_tools_exist_in_the_runtime():
    agent = build_agent(FakeModel(script=[]), fake_trail())
    assert set(agent.nodes["tools"].bound.tools_by_name) == {"search_web", "read_page", "read_file"}


def test_looping_model_is_stopped_and_searches_stay_within_the_limit():
    endless = [
        tool_request("search_web", {"query": f"venus {i}"}, f"call_{i}")
        for i in range(MAX_MODEL_CALLS + 5)
    ]
    model, messages, trail = run(endless)

    assert len(model.received) == MAX_MODEL_CALLS
    assert "limits exceeded" in messages[-1].text
    assert len(trail._search_fn.calls) == MAX_SEARCHES
    statuses = [json.loads(m.content)["status"] for m in tool_messages(messages)]
    assert statuses.count("limit_reached") == len(statuses) - MAX_SEARCHES


def test_parallel_tool_calls_in_one_reply_respect_the_limit():
    many = AIMessage(content="", tool_calls=[
        {"name": "search_web", "args": {"query": f"q{i}"}, "id": f"c{i}"} for i in range(6)
    ])
    _, messages, trail = run([many, AIMessage("Done")])

    statuses = [json.loads(m.content)["status"] for m in tool_messages(messages)]
    assert sorted(statuses) == ["limit_reached"] * 2 + ["ok"] * 4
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
