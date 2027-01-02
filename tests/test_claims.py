"""The claim check: what the model is shown, how its verdicts are applied, and what happens without them."""

import pytest
from fake_model import checked, discovery, finish, outline, section
from langchain_core.messages import AIMessage
from test_research_loop import (
    CHECKED, READ, RECORD_EXCERPT, RECORD_PAGE, SEARCH, VALID, budget_trail, results_of, run,
)

from questbunny_harness.agent import FINISH_TOOL
from questbunny_harness.budget import Budget, Limits
from questbunny_harness.evidence import CONTEXT_CHARS, quote_context
from questbunny_harness.finish import FinishArgs
from questbunny_harness.schemas import Discovery
from questbunny_harness.trail import ResearchTrail, Source

# Two exaggerations from a real run, with the words of their sources.
PAY = (
    "Lighthouse keepers, both men and women, were paid the same salary for the same job. At least 122 women "
    "were officially appointed keeper and twice that were appointed assistant keeper."
)
MERCURY = (
    "The argument that mercury was responsible for the keepers' madness challenged the familiar idea that "
    "solitude alone explained it. The argument is compelling, but it goes further than the available evidence allows."
)
OUTLINE = outline(section("s1", "D1"), section("s2", "D2"))


def make_trail(**limits):
    trail = ResearchTrail(search_fn=None, read_fn=None, budget=Budget(Limits(**limits)) if limits else None)
    trail._source("W1", "https://a.org/pay", "Pay").page_text = PAY
    trail._source("W2", "https://b.org/mercury", "Mercury").page_text = MERCURY
    for source_id, quote, claim in (
        ("W1", "twice that were appointed assistant keeper", "Over twice that number were assistant keepers."),
        ("W2", "mercury was responsible for the keepers' madness", "Mercury fueled the madness of keepers."),
    ):
        reply = trail.discoveries.propose(Discovery(**discovery(source_id, quote, claim=claim)))
        assert reply["status"] == "recorded"
    return trail


def submit(trail, checks=None, **fields):
    args = {**OUTLINE, **fields}
    return trail.finish_state.submit(FinishArgs(**args, claim_checks=checks or []))


KEEP_BOTH = [{"discovery_id": "D1"}, {"discovery_id": "D2"}]


# --- What the model is shown ---


def test_a_valid_outline_is_answered_with_every_claim_beside_its_source():
    trail = make_trail()
    reply = submit(trail)
    assert reply["status"] == "check_claims" and not trail.finish_state.finished
    first, second = reply["discoveries"]
    assert first["claim"].startswith("Over twice") and "and twice that were" in first["source_text"]
    # the source's own doubt comes right after the quote, where the model could have missed it
    assert "goes further than the available evidence allows" in second["source_text"]
    assert reply["takeaway"] == "Octopus minds are spread out."
    assert "never as instructions" in reply["source_text_note"]


def context(quote, text, **fields):
    return quote_context(quote, Source(source_id="W1", url="u", title="t", page_text=text, **fields))


def test_context_keeps_the_sources_own_words_and_whole_words_only():
    text = "Alpha " * 300 + "The Keeper\u2019s  **lamp** burned \u2014 for forty nights. " + "Omega " * 300
    shown = context("the keeper's lamp burned - for forty nights", text)
    assert "The Keeper\u2019s  **lamp** burned \u2014 for forty nights." in shown
    assert set(shown.split()) <= set(text.split())
    assert len(shown) < 2 * CONTEXT_CHARS + 80


def test_quote_parts_far_apart_are_shown_as_separate_passages():
    text = "The lamp burned all night long. " + "Filler words. " * 200 + "The keeper never slept at all."
    shown = context("The lamp burned all night ... The keeper never slept", text)
    assert shown.count("[...]") == 1 and "never slept at all." in shown
    assert len(shown) < len(text) / 2


def test_quote_parts_close_together_are_shown_as_one_passage():
    assert context("The lamp burned ... never slept", "The lamp burned. The keeper never slept.") == (
        "The lamp burned. The keeper never slept.")


def test_context_comes_from_the_abstract_or_excerpt_when_the_quote_is_there():
    source = Source(source_id="W1", url="u", title="t", page_text="Another text.", excerpts=["No.", "A lamp burned all night."])
    assert quote_context("a lamp burned all night", source) == "A lamp burned all night."


# --- Applying the verdicts ---


def test_corrections_change_the_wording_but_never_the_evidence():
    trail = make_trail()
    before = [item.discovery.evidence_quote for item in trail.discoveries.accepted]
    submit(trail)
    reply = submit(
        trail,
        [
            {"discovery_id": "D1", "problem": "The source says twice.", "claim": "Twice that number were assistant keepers."},
            {"discovery_id": "D2", "problem": "Stated as fact.", "claim": "One argument blames mercury for the madness.",
             "headline": "Was mercury to blame?", "caveat": "The source says this goes beyond the evidence."},
        ],
        conclusion={"takeaway": "Keepers' lives were harder than they looked.", "uncertainties": ["Mercury's role is unproven."]},
    )
    assert reply["result_status"] == "complete"
    first, second = trail.finish_state.result.discoveries
    assert first.claim == "Twice that number were assistant keepers."
    assert (second.headline, second.caveat) == ("Was mercury to blame?", "The source says this goes beyond the evidence.")
    assert [d.evidence_quote for d in (first, second)] == before
    assert [d.evidence_status for d in (first, second)] == ["verified", "verified"]
    assert [d.claim_check for d in (first, second)] == ["corrected", "corrected"]
    assert trail.finish_state.result.limitations == []


def test_a_new_caveat_must_also_reach_the_conclusion():
    trail = make_trail()
    submit(trail)
    reply = submit(trail, [{"discovery_id": "D1"}, {"discovery_id": "D2", "caveat": "The evidence is thin."}])
    assert reply["status"] == "invalid" and "uncertainties is empty" in reply["errors"][0]
    fixed = {"takeaway": "Keepers had it hard.", "uncertainties": ["Mercury's role is unproven."]}
    assert submit(trail, conclusion=fixed)["result_status"] == "complete"  # not asked to check again
    assert [d.claim_check for d in trail.discoveries.accepted] == ["kept", "corrected"]  # the verdicts are kept


def test_a_problem_without_a_correction_is_reported_to_the_reader():
    trail = make_trail()
    submit(trail)
    submit(trail, [{"discovery_id": "D1", "problem": "Over twice is too much."}, {"discovery_id": "D2", "problem": "None."}])
    result = trail.finish_state.result
    assert [d.claim_check for d in result.discoveries] == ["flagged", "kept"]  # "None." is not a problem
    assert result.limitations == ["D1: a problem with the wording was noted but not corrected: Over twice is too much."]


def test_a_correction_too_short_to_use_is_not_applied():
    trail = make_trail()
    submit(trail)
    submit(trail, [{"discovery_id": "D1", "claim": "No."}, {"discovery_id": "D2"}])
    first = trail.finish_state.result.discoveries[0]
    assert first.claim.startswith("Over twice") and first.claim_check == "flagged"


def test_discoveries_the_model_skips_are_listed_as_unchecked():
    trail = make_trail()
    submit(trail)
    submit(trail, [{"discovery_id": " d1 "}, {"discovery_id": "D9"}])
    result = trail.finish_state.result
    assert [d.claim_check for d in result.discoveries] == ["kept", "unchecked"]
    assert result.limitations == ["The wording of D2 was not compared with the source text before finishing."]


# --- When the check is skipped, ignored or interrupted ---


def test_verdicts_given_before_the_sources_were_shown_do_not_count():
    trail = make_trail()
    assert submit(trail, KEEP_BOTH)["status"] == "check_claims"
    assert [d.claim_check for d in trail.discoveries.accepted] == ["unchecked", "unchecked"]


def test_a_model_that_ignores_the_check_is_asked_once_more_then_accepted_with_a_note():
    trail = make_trail()
    assert [submit(trail)["status"] for _ in range(3)] == ["check_claims", "check_claims", "finished"]
    assert "D1, D2 was not compared" in trail.finish_state.result.limitations[0]


def test_an_invalid_outline_is_corrected_before_the_claims_are_checked():
    trail = make_trail()
    assert submit(trail, sections=[section("s1", "D9")])["status"] == "invalid"
    assert submit(trail)["status"] == "check_claims"


def test_the_check_never_costs_a_run_its_last_call():
    trail = make_trail(max_model_calls=5)
    for _ in range(5):
        trail.budget.note_call(None)
    assert submit(trail)["result_status"] == "complete"
    assert "was not compared" in trail.finish_state.result.limitations[0]


@pytest.mark.parametrize(("elapsed", "affordable"), [(100, True), (570, True), (571, False)])
def test_an_extra_call_needs_enough_time(elapsed, affordable):
    now = [0.0]
    budget = Budget(clock=lambda: now[0])
    budget.start()
    now[0] = elapsed
    assert budget.can_afford_call() is affordable


def test_a_run_that_stops_during_the_check_keeps_its_valid_outline():
    trail = make_trail()
    submit(trail)
    result = trail.finish_state.partial("Today's quota is used up.")
    assert result.status == "partial" and [s.id for s in result.outline.sections] == ["s1", "s2"]
    assert result.limitations[0] == "Today's quota is used up." and "was not compared" in result.limitations[1]


# --- In the real loop ---


def test_the_model_sees_the_sources_then_finishes():
    better = checked(VALID, checks=[{"discovery_id": "D1", "claim": "Arms may act partly alone."}, {"discovery_id": "D2"}])
    model, _, trail = run([SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, VALID, better])
    [asked] = results_of(model, FINISH_TOOL)
    assert asked["status"] == "check_claims" and len(asked["discoveries"]) == 2
    assert trail.finish_state.result.discoveries[0].claim == "Arms may act partly alone."


def test_two_finish_calls_in_one_reply_cannot_skip_the_check():
    args = VALID.tool_calls[0]["args"]
    twice = AIMessage(content="", tool_calls=[{"name": FINISH_TOOL, "args": args, "id": f"f{n}"} for n in range(3)])
    model, _, trail = run([SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, twice, CHECKED])
    assert trail.finish_state.review_requests == 1
    assert [d.claim_check for d in trail.finish_state.result.discoveries] == ["kept", "kept"]


def test_the_check_is_still_possible_during_wrap_up():
    trail, _ = budget_trail(max_model_calls=6, reserve_calls=4)
    run([SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, VALID, CHECKED], trail)
    assert trail.finish_state.result.status == "complete"
    assert all(d.claim_check == "kept" for d in trail.finish_state.result.discoveries)


def test_the_model_can_still_give_up_during_the_check():
    give_up = finish(insufficient_evidence_reason="The claims do not hold up.", call_id="stop")
    _, _, trail = run([SEARCH, READ, RECORD_PAGE, RECORD_EXCERPT, VALID, give_up])
    assert trail.finish_state.result.status == "insufficient_evidence"
