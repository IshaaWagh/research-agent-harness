"""The recorded plan: its schema, the gate before research, revisions, and where it ends up."""


import pytest
from fake_model import plan, tool_request
from fake_research import OCTOPUS_URL, fake_trail
from langchain_core.messages import ToolMessage
from pydantic import ValidationError
from test_research_loop import READ, RECORD_EXCERPT, RECORD_PAGE, SEARCH, VALID, CHECKED, results_of, run

from questbunny_harness.schemas import MAX_PLAN_REVISIONS, Plan


def make_plan(**fields):
    return Plan(**plan(**fields).tool_calls[0]["args"])


def test_tags_and_angles_are_cleaned():
    made = make_plan(tags=[" Octopus ", "octopus", "", "Animal  Minds"], angles=["Who decides?", "who decides?", " "])
    assert made.tags == ["octopus", "animal minds"]
    assert made.angles == ["Who decides?"]


@pytest.mark.parametrize("bad", [
    {"tags": []}, {"tags": ["  "]}, {"tags": list("abcdefg")}, {"angles": [""]}, {"seeking": ["trivia"]},
    {"seeking": []}, {"source_types": ["tiktok"]}, {"understanding": "Octopuses."},
])
def test_unusable_plans_are_rejected(bad):
    with pytest.raises(ValidationError):
        make_plan(**bad)


def test_research_before_a_plan_is_refused_at_no_cost():
    trail = fake_trail(require_plan=True)
    assert trail.search("octopus")["status"] == "plan_required"
    assert trail.read(OCTOPUS_URL)["status"] == "plan_required"
    assert (trail.searches_used, trail.reads_used, trail.steps) == (0, 0, [])

    trail.record_plan(make_plan())
    assert trail.search("octopus")["status"] == "ok"


def test_a_plan_can_be_revised_only_so_often():
    trail = fake_trail()
    trail.record_plan(make_plan())
    replies = [trail.record_plan(make_plan(tags=[f"tag{i}"]))["status"] for i in range(MAX_PLAN_REVISIONS + 1)]
    assert replies == ["recorded"] * MAX_PLAN_REVISIONS + ["limit_reached"]
    assert trail.plan.tags == [f"tag{MAX_PLAN_REVISIONS - 1}"]  # the refused one did not replace it


def test_the_plan_is_part_of_the_result_in_camelcase():
    trail = fake_trail(require_plan=True)
    run([plan(), SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, VALID, CHECKED], trail)
    result = trail.finish_state.result
    assert result.status == "complete"
    data = result.model_dump(by_alias=True, mode="json")["plan"]
    assert set(data) == {"understanding", "tags", "searchIntent", "angles", "seeking", "sourceTypes"}


def test_a_model_that_skips_the_plan_is_told_and_can_recover():
    trail = fake_trail(require_plan=True)
    again = tool_request("search_web", {"query": "octopus"}, "s2")
    model, _, _ = run([SEARCH, plan(), again, READ, RECORD_PAGE, RECORD_EXCERPT, VALID, CHECKED], trail)
    assert [r["status"] for r in results_of(model, "search_web")] == ["plan_required", "ok"]
    assert trail.finish_state.result.status == "complete"


def test_an_invalid_plan_goes_back_to_the_model_as_an_error():
    trail = fake_trail(require_plan=True)
    model, _, _ = run([plan("bad", seeking=["trivia"]), plan("good"), SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, VALID, CHECKED], trail)
    [error] = [m for m in model.received[1] if isinstance(m, ToolMessage)]
    assert error.status == "error" and "seeking" in error.text
    assert trail.plan is not None and trail.plan_revisions == 0


def test_a_required_plan_that_never_came_is_listed_as_a_limitation():
    result = fake_trail(require_plan=True).finish_state.partial("Stopped.")
    assert result.plan is None and "No research plan was recorded." in result.limitations
