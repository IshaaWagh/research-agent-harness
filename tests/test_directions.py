"""Directions (Burrow Bubbles): what is checked, what the model is told, and where they end up."""

import pytest
from fake_model import direction, outline, section
from fake_research import JOURNAL_URL
from test_claims import make_trail
from test_research_loop import CHECKED, READ, RECORD_EXCERPT, RECORD_PAGE, SEARCH, VALID, results_of, run

from questbunny_harness.agent import FINISH_TOOL
from questbunny_harness.directions import validate_directions
from questbunny_harness.finish import FinishArgs
from questbunny_harness.schemas import MAX_CORRECTIONS, Direction
from questbunny_harness.trace import print_result

CAVES = direction("Who volunteers for cave studies?")
SQUID = direction("How squid change colour", "D2")
SUBJECT = "How octopuses think"
KEEP = [{"discovery_id": "D1"}, {"discovery_id": "D2"}]


def problems(*directions, trail=None):
    return validate_directions([Direction(**d) for d in directions], SUBJECT, trail or make_trail())


def submit(trail, *directions, **fields):
    args = {**outline(section("s1", "D1"), section("s2", "D2")), "directions": list(directions), **fields}
    return trail.finish_state.submit(FinishArgs(**args))


def test_good_directions_pass():
    assert problems(CAVES, SQUID) == []
    assert problems(CAVES, SQUID, direction("The physics of lamp oil"), direction("Sailors' ghost stories")) == []


@pytest.mark.parametrize("given", [[], [CAVES]])
def test_too_few_are_refused(given):
    [error] = problems(*given)
    assert f"has {len(given)} entries" in error and "2 to 4" in error


@pytest.mark.parametrize("label", ["Learn more", "Go deeper!", "Explore this topic further", "The hidden truth", "Read more about it"])
def test_vague_labels_are_refused(label):
    [error] = problems(CAVES, direction(label))
    assert "too vague" in error


@pytest.mark.parametrize("label", ["Hidden rivers of London", "The history of glass", "Deep-sea vents", "\u6df1\u6d77\u306e\u8b0e"])
def test_specific_labels_using_common_words_are_fine(label):
    assert problems(CAVES, direction(label)) == []


def test_two_ways_to_the_same_place_are_refused():
    [error] = problems(SQUID, direction("Squid: how colour change"))
    assert "same place as direction 1" in error


def test_a_direction_must_lead_away_from_the_subject():
    [error] = problems(CAVES, direction("How do octopuses think?"))
    assert "repeats the subject" in error


def test_a_direction_needs_a_real_discovery_a_destination_and_a_connection():
    errors = problems(direction("Ship cats", "D9"), direction(" "), direction("Fog horns", connection=" "))
    assert "unknown discovery 'D9'. Recorded discoveries: D1, D2." in errors[0]
    assert "empty destination" in errors[1] and "empty connection" in errors[2]


def test_a_starting_page_must_have_been_seen_in_this_run():
    trail = make_trail()
    trail._add_lead("https://a.org/caves", "Cave diaries", "search 1")
    assert problems(CAVES | {"lead_url": "https://a.org/caves"}, SQUID, trail=trail) == []
    [error] = problems(CAVES | {"lead_url": "https://invented.org/x"}, SQUID, trail=trail)
    assert "did not appear in this run" in error


# --- Through finish ---


def test_the_result_has_checked_directions_with_application_ids():
    trail = make_trail()
    trail._add_lead("https://a.org/caves", "Cave diaries", "search 1")
    chosen = (CAVES | {"lead_url": "https://a.org/caves", "action_cue": "Meet the people", "from_discovery_id": " d1 "}, SQUID)
    asked = submit(trail, *chosen)
    assert [d["destination"] for d in asked["directions"]] == ["Who volunteers for cave studies?", "How squid change colour"]
    assert submit(trail, *chosen, claim_checks=KEEP)["result_status"] == "complete"

    first, second = trail.finish_state.result.model_dump(by_alias=True)["directions"]
    assert first == {
        "id": "B1", "destination": "Who volunteers for cave studies?", "connection": "It follows from D1.",
        "actionCue": "Meet the people", "fromDiscoveryId": "D1", "leadUrl": "https://a.org/caves", "leadTitle": "Cave diaries"}
    assert (second["id"], second["leadUrl"]) == ("B2", "")


def test_bad_directions_go_back_to_the_model_and_then_degrade_the_result():
    trail = make_trail()
    invented = CAVES | {"lead_url": "https://invented.org/x"}
    for _ in range(MAX_CORRECTIONS):
        assert submit(trail, invented, SQUID)["status"] == "invalid"
    assert submit(trail, invented, SQUID)["result_status"] == "degraded"
    result = trail.finish_state.result
    assert len(result.directions) == 2 and result.directions[0].lead_url == ""  # the invented page is not passed on
    assert "did not appear in this run" in result.validation_errors[0]


def test_insufficient_evidence_has_no_directions():
    trail = make_trail()
    submit(trail, CAVES, SQUID, insufficient_evidence_reason="Too thin.")
    assert trail.finish_state.result.directions == []


def test_a_run_stopped_during_the_claim_check_keeps_its_directions():
    trail = make_trail()
    submit(trail, CAVES, SQUID)
    assert [d.id for d in trail.finish_state.partial("Stopped.").directions] == ["B1", "B2"]


def test_an_unused_lead_can_be_a_starting_point_in_the_real_loop(capsys):
    def with_lead(message):
        call = message.tool_calls[0]
        directions = [CAVES | {"lead_url": JOURNAL_URL, "action_cue": "Meet the people"}, SQUID]
        changed = {**call, "args": {**call["args"], "directions": directions}}
        return message.model_copy(update={"tool_calls": [changed]})

    model, _, trail = run([SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, with_lead(VALID), with_lead(CHECKED)])
    assert results_of(model, FINISH_TOOL)[0]["status"] == "check_claims"
    print_result(trail.finish_state.result)
    out = capsys.readouterr().out
    assert "Where next (suggestions, not researched yet):\nB1. Who volunteers for cave studies? [Meet the people]" in out
    assert f"start at: a study of octopus arms - {JOURNAL_URL}" in out
