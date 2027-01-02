"""Tests for finishing a run: corrections, degraded and insufficient results, partial results, output shape."""

import json
from concurrent.futures import ThreadPoolExecutor

from fake_model import discovery, outline, section

from questbunny_harness.finish import FinishArgs
from questbunny_harness.schemas import MAX_CORRECTIONS, Discovery, ResearchResult
from questbunny_harness.trail import ResearchTrail

PAGE_ID, EXCERPT_ID = "W111111", "W222222"
PAGE = (
    "The first keeper kept a ledger of every ship that passed after dark. "
    "A second keeper recorded the weather twice each day for thirty years."
)
EXCERPT = "Local legend says a lamp once burned for forty nights without any oil being added."
LEDGER = "kept a ledger of every ship that passed after dark"
WEATHER = "recorded the weather twice each day for thirty years"
LAMP = "a lamp once burned for forty nights without any oil being added"


def make_trail(*, with_discoveries=2):
    trail = ResearchTrail(search_fn=None, read_fn=None)
    trail.task = "lighthouse keepers"
    trail._source(PAGE_ID, "https://www.example.org/page", "A page").page_text = PAGE
    trail._source(EXCERPT_ID, "https://other.net/post", "A post").excerpts.append(EXCERPT)
    proposals = [
        (PAGE_ID, LEDGER, "The keeper logged all passing ships."),
        (PAGE_ID, WEATHER, "Weather was logged for three decades."),
        (EXCERPT_ID, LAMP, "Legend claims a lamp burned forty nights unfuelled."),
    ]
    for number, (source, quote, claim) in enumerate(proposals[:with_discoveries], 1):
        trail.discoveries.propose(Discovery(**discovery(source, quote, headline=f"Headline {number}", claim=claim)))
    return trail


def submit(trail, args):
    return trail.finish_state.submit(FinishArgs(**args))


def accept(trail, args):
    """Finish with a valid outline, then again with a verdict on every discovery."""
    assert submit(trail, args)["status"] == "check_claims"
    checks = [{"discovery_id": item.id} for item in trail.discoveries.accepted]
    return submit(trail, {**args, "claim_checks": checks})


def valid():
    return outline(section("s1", "D1"), section("s2", "D2", depends_on=["s1"]))


def invalid():
    return outline(section("s1", "D1"), section("s2", "D9"))  # D9 does not exist


# --- A valid outline ---


def test_valid_outline_gives_a_complete_result_built_from_stored_state():
    trail = make_trail(with_discoveries=3)
    args = outline(
        section("s1", "D1"), section("s2", "D3", depends_on=["s1"]),
        uncertainties=["The lamp story is folklore."],
        limitations=["Only two sources were read."],
    )

    reply = accept(trail, args)

    assert reply == {"status": "finished", "result_status": "complete", "warnings": [
        "Section 's2' rests only on evidence found in search excerpts, not in pages that were read."]}
    result = trail.finish_state.result
    assert result.status == "complete" and result.query == "lighthouse keepers"
    assert result.outline.subject == "How octopuses think"
    assert [(d.id, d.evidence_status) for d in result.discoveries] == [
        ("D1", "verified"), ("D2", "verified"), ("D3", "excerpt_only")]
    assert result.unused_discovery_ids == ["D2"]
    assert [(s.id, s.domain, s.was_read) for s in result.sources] == [
        (PAGE_ID, "example.org", True), (EXCERPT_ID, "other.net", False)]  # "www." removed
    assert result.limitations[0] == "Only two sources were read."
    assert "Section 's2' rests only on evidence" in result.limitations[1]
    assert result.validation_errors == []
    assert trail.finish_state.finished


def test_result_carries_the_application_copy_of_the_evidence():
    # The outline only names IDs; quotes and claims come from what the application stored.
    trail = make_trail()
    accept(trail, valid())
    [first, _] = trail.finish_state.result.discoveries
    assert (first.evidence_quote, first.claim) == (LEDGER, "The keeper logged all passing ships.")
    assert "evidence_quote" not in json.dumps(valid())


def test_rejected_proposals_are_noted_in_the_limitations():
    trail = make_trail()
    trail.discoveries.propose(Discovery(**discovery(PAGE_ID, "a quote that is nowhere in any source text")))
    accept(trail, valid())
    assert trail.finish_state.result.limitations == ["1 proposed discoveries were rejected by the evidence check."]


def test_finishing_twice_keeps_the_first_result():
    trail = make_trail()
    accept(trail, valid())
    first = trail.finish_state.result
    assert submit(trail, outline(section("x", "D1")))["status"] == "already_finished"
    assert trail.finish_state.result is first


# --- Correction ---


def test_invalid_outline_returns_errors_and_counts_down_the_corrections():
    trail = make_trail()

    first = submit(trail, invalid())
    second = submit(trail, invalid())

    assert first["status"] == "invalid" and first["corrections_left"] == 2
    assert first["errors"] == ["Section 's2' refers to unknown discovery 'D9'. Recorded discoveries: D1, D2."]
    assert second["corrections_left"] == 1
    assert trail.finish_state.result is None and not trail.finish_state.finished


def test_a_correction_can_succeed():
    trail = make_trail()
    submit(trail, invalid())

    reply = accept(trail, valid())

    assert reply["result_status"] == "complete"
    assert trail.finish_state.failures == 1
    assert trail.finish_state.result.validation_errors == []


def test_correction_may_follow_more_research():
    trail = make_trail(with_discoveries=1)
    assert submit(trail, valid())["status"] == "invalid"  # D2 does not exist yet
    trail.discoveries.propose(Discovery(**discovery(PAGE_ID, WEATHER, headline="Headline 2", claim="Weather was logged for decades.")))
    assert accept(trail, valid())["result_status"] == "complete"


# --- Degraded and insufficient results ---


def test_still_invalid_after_two_corrections_is_degraded_and_nothing_is_dropped():
    trail = make_trail()
    for _ in range(MAX_CORRECTIONS):
        assert submit(trail, invalid())["status"] == "invalid"

    final = submit(trail, invalid())

    assert final["status"] == "finished" and final["result_status"] == "degraded"
    result = trail.finish_state.result
    assert result.status == "degraded"
    assert [s.id for s in result.outline.sections] == ["s1", "s2"]  # the invalid section is kept as submitted
    assert result.outline.sections[1].discovery_ids == ["D9"]
    assert result.validation_errors == ["Section 's2' refers to unknown discovery 'D9'. Recorded discoveries: D1, D2."]
    assert "failed validation after 2 corrections" in " ".join(result.limitations)
    assert [d.id for d in result.discoveries] == ["D1", "D2"]  # valid evidence is still all there


def test_too_little_supported_material_is_insufficient_evidence_not_degraded():
    trail = make_trail(with_discoveries=1)
    for _ in range(MAX_CORRECTIONS):
        submit(trail, valid())

    submit(trail, valid())

    result = trail.finish_state.result
    assert result.status == "insufficient_evidence" and result.outline is None
    assert result.validation_errors[0].startswith("Only 1 evidence-backed discoveries are recorded")
    assert [d.id for d in result.discoveries] == ["D1"]


def test_model_can_declare_insufficient_evidence_with_nothing_recorded():
    trail = make_trail(with_discoveries=0)

    reply = submit(trail, {"insufficient_evidence_reason": "Every source I found was a social media post."})

    assert reply == {"status": "finished", "result_status": "insufficient_evidence"}
    result = trail.finish_state.result
    assert (result.status, result.outline, result.discoveries) == ("insufficient_evidence", None, [])
    assert result.limitations == ["Every source I found was a social media post."]


def test_insufficient_evidence_keeps_the_discoveries_that_were_supported():
    trail = make_trail(with_discoveries=1)
    submit(trail, {"insufficient_evidence_reason": "One supported discovery is not a narrative.", "limitations": ["Few sources."]})
    result = trail.finish_state.result
    assert [d.id for d in result.discoveries] == ["D1"]
    assert result.limitations == ["One supported discovery is not a narrative.", "Few sources."]
    assert result.unused_discovery_ids == ["D1"]


# --- Partial results ---


def test_partial_result_keeps_the_valid_discoveries_and_is_not_final():
    trail = make_trail()

    result = trail.finish_state.partial("The run ended before the model called finish.")

    assert result.status == "partial" and result.outline is None
    assert [d.id for d in result.discoveries] == ["D1", "D2"]
    assert result.limitations == ["The run ended before the model called finish."]
    assert trail.finish_state.result is None and not trail.finish_state.finished


def test_partial_result_with_nothing_recorded_is_honest_about_it():
    result = make_trail(with_discoveries=0).finish_state.partial("Gemini was unavailable.")
    assert (result.status, result.discoveries, result.sources) == ("partial", [], [])


# --- Output shape ---


def test_serialized_result_uses_the_camelcase_contract():
    trail = make_trail()
    accept(trail, outline(
        section("s1", "D1"), section("s2", "D2", depends_on=["s1"]),
        enrichment_leads=[{"section_id": "s1", "lead": "Search the harbour archive.", "why": "It may hold logbooks."}],
    ))

    data = trail.finish_state.result.model_dump(by_alias=True, mode="json")

    assert set(data) == {"status", "query", "plan", "outline", "directions", "discoveries", "sources", "unusedDiscoveryIds",
                         "validationErrors", "limitations"}
    assert set(data["outline"]) == {"subject", "angle", "openingSectionId", "sections", "conclusion", "enrichmentLeads"}
    assert set(data["outline"]["sections"][1]) == {"id", "purpose", "structure", "discoveryIds", "dependsOn"}
    assert data["outline"]["enrichmentLeads"][0]["sectionId"] == "s1"
    assert set(data["discoveries"][0]) == {"id", "headline", "claim", "whyInteresting", "kind", "caveat",
                                           "evidenceQuote", "evidenceStatus", "claimCheck", "sourceId"}
    assert set(data["sources"][0]) == {"id", "url", "title", "domain", "wasRead", "citation"}
    json.dumps(data)  # plain JSON types only


def test_the_model_still_sends_snake_case():
    # Aliases are for output only: the tool input schema uses the snake_case names.
    properties = FinishArgs.model_json_schema()["properties"]
    assert "opening_section_id" in properties and "openingSectionId" not in properties
    assert ResearchResult.model_json_schema()["properties"].keys() >= {"unused_discovery_ids"}


def test_parallel_finish_calls_produce_one_result():
    trail = make_trail()
    submit(trail, valid())
    args = {**valid(), "claim_checks": [{"discovery_id": "D1"}, {"discovery_id": "D2"}]}
    with ThreadPoolExecutor(max_workers=6) as pool:
        replies = list(pool.map(lambda _: submit(trail, args)["status"], range(6)))
    assert replies.count("finished") == 1 and replies.count("already_finished") == 5
