"""Tests for outline validation: every rule, and the cases that must stay valid."""

import copy

import pytest
from fake_model import discovery, outline, section

from questbunny_harness.outline import validate_outline
from questbunny_harness.schemas import Discovery, Outline
from questbunny_harness.trail import ResearchTrail

PAGE_ID, EXCERPT_ID = "W111111", "W222222"
PAGE = (
    "The first keeper kept a ledger of every ship that passed after dark. "
    "A second keeper recorded the weather twice each day for thirty years. "
    "Winter storms sometimes cut the island off from the mainland for weeks."
)
EXCERPT = "Local legend says a lamp once burned for forty nights without any oil being added."


def make_store(*, weak_caveat=False):
    """Three discoveries: D1 and D2 verified (page), D3 excerpt only."""
    trail = ResearchTrail(search_fn=None, read_fn=None)
    trail._source(PAGE_ID, "https://example.org/page", "A page").page_text = PAGE
    trail._source(EXCERPT_ID, "https://other.net/post", "A post").excerpts.append(EXCERPT)
    store = trail.discoveries
    quotes = [
        (PAGE_ID, "kept a ledger of every ship that passed after dark", "The keeper logged all passing ships.", {}),
        (PAGE_ID, "recorded the weather twice each day for thirty years", "Weather was logged for three decades.", {}),
        (EXCERPT_ID, "a lamp once burned for forty nights without any oil being added",
         "Legend claims a lamp burned forty nights unfuelled.", {"caveat": "Folklore, not documented."} if weak_caveat else {}),
    ]
    for number, (source, quote, claim, extra) in enumerate(quotes, 1):
        store.propose(Discovery(**discovery(source, quote, headline=f"Headline {number}", claim=claim, **extra)))
    return store


def good(**changes):
    args = outline(
        section("s1", "D1"),
        section("s2", "D2", depends_on=["s1"], structure="investigation"),
        uncertainties=[],
    )
    args.update(changes)
    return args


def check(args, store=None):
    return validate_outline(Outline(**args), store or make_store())


def test_a_well_formed_outline_has_no_errors():
    result = check(good())
    assert result.errors == [] and result.warnings == []


def test_every_section_structure_is_allowed():
    for structure in ["explanation", "story", "artifact", "investigation", "comparison", "debate",
                      "demonstration", "connection", "collection", "open_question"]:
        assert check(good(sections=[section("s1", "D1", structure=structure)])).errors == []


def test_too_few_discoveries_cannot_support_a_narrative():
    trail = ResearchTrail(search_fn=None, read_fn=None)
    trail._source(PAGE_ID, "https://example.org/page", "A page").page_text = PAGE
    trail.discoveries.propose(Discovery(**discovery(PAGE_ID, "kept a ledger of every ship that passed after dark")))

    errors = check(good(sections=[section("s1", "D1")]), trail.discoveries).errors

    assert errors == [
        "Only 1 evidence-backed discoveries are recorded, and a narrative needs at least 2. Record more "
        "discoveries, or call finish with insufficient_evidence_reason instead of an outline."
    ]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"subject": "  "}, "subject is empty."),
        ({"angle": ""}, "angle is empty."),
        ({"conclusion": {"takeaway": " ", "uncertainties": []}}, "conclusion.takeaway is empty."),
        ({"sections": [], "opening_section_id": ""}, "sections is empty."),
    ],
)
def test_required_text_and_sections(changes, message):
    assert any(e.startswith(message) for e in check(good(**changes)).errors)


def test_duplicate_section_ids():
    args = good(sections=[section("s1", "D1"), section("s1", "D2")])
    assert "Section id 's1' is used 2 times. Section ids must be unique." in check(args).errors


def test_opening_section_must_exist():
    errors = check(good(opening_section_id="intro")).errors
    assert errors == ["opening_section_id 'intro' does not match any section id (s1, s2)."]


def test_opening_section_must_come_first():
    errors = check(good(opening_section_id="s2")).errors
    assert "The opening section 's2' must be the first section, but the first is 's1'." in errors


def test_opening_section_cannot_depend_on_another():
    args = good(sections=[section("s1", "D1", depends_on=["s2"]), section("s2", "D2")])
    errors = check(args).errors
    assert "The opening section must not depend on other sections." in errors
    assert "Section 's1' depends on 's2', which does not come before it." in errors


def test_every_section_needs_a_discovery():
    errors = check(good(sections=[section("s1", "D1"), section("s2")])).errors
    assert errors == ["Section 's2' lists no discovery_ids. Every section needs at least one recorded discovery."]


def test_unknown_discovery_lists_the_recorded_ones():
    errors = check(good(sections=[section("s1", "D1"), section("s2", "D7")])).errors
    assert errors == ["Section 's2' refers to unknown discovery 'D7'. Recorded discoveries: D1, D2, D3."]


def test_a_rejected_proposal_is_not_a_discovery():
    store = make_store()
    store.propose(Discovery(**discovery(PAGE_ID, "words that are nowhere in this page at all today")))
    errors = check(good(sections=[section("s1", "D1"), section("s2", "D4")]), store).errors
    assert "refers to unknown discovery 'D4'" in errors[0]


def test_repeated_discovery_in_one_section():
    assert "Section 's1' lists discovery 'D1' 2 times." in check(good(sections=[section("s1", "D1", "D1")])).errors


def test_a_discovery_may_be_used_by_several_sections():
    assert check(good(sections=[section("s1", "D1"), section("s2", "D1", "D2", depends_on=["s1"])])).errors == []


@pytest.mark.parametrize(
    ("depends_on", "message"),
    [
        (["s9"], "Section 's2' depends on unknown section 's9'."),
        (["s2"], "Section 's2' depends on itself."),
        (["s3"], "Section 's2' depends on 's3', which does not come before it."),
    ],
)
def test_dependencies_must_exist_and_come_earlier(depends_on, message):
    args = good(sections=[section("s1", "D1"), section("s2", "D2", depends_on=depends_on), section("s3", "D3")],
                conclusion={"takeaway": "x", "uncertainties": ["Folklore."]})
    assert message in check(args).errors


def test_dependency_cycles_are_impossible_because_only_earlier_sections_count():
    args = good(sections=[section("s1", "D1"), section("s2", "D2", depends_on=["s3"]), section("s3", "D3", depends_on=["s2"])],
                conclusion={"takeaway": "x", "uncertainties": ["Folklore."]})
    errors = check(args).errors
    assert "Section 's2' depends on 's3', which does not come before it." in errors
    assert len(errors) == 1  # s3 -> s2 is a valid backward dependency


def test_excerpt_only_evidence_needs_uncertainties_and_warns():
    args = good(sections=[section("s1", "D1"), section("s2", "D3", depends_on=["s1"])])
    result = check(args)
    assert result.errors == [
        "conclusion.uncertainties is empty, but the outline uses discoveries whose evidence is "
        "abstract-only, excerpt-only or that carry a caveat (D3). Name what remains uncertain."
    ]
    assert result.warnings == ["Section 's2' rests only on evidence found in search excerpts, not in pages that were read."]


def test_uncertainties_satisfy_the_rule_but_blank_ones_do_not():
    sections = [section("s1", "D1"), section("s2", "D3", depends_on=["s1"])]
    assert check(good(sections=sections, conclusion={"takeaway": "x", "uncertainties": ["The lamp story is folklore."]})).errors == []
    assert check(good(sections=sections, conclusion={"takeaway": "x", "uncertainties": ["  "]})).errors != []


def test_a_section_mixing_verified_and_excerpt_evidence_does_not_warn():
    args = good(sections=[section("s1", "D1", "D3")], conclusion={"takeaway": "x", "uncertainties": ["Folklore."]})
    result = check(args)
    assert result.errors == [] and result.warnings == []


def test_a_caveat_also_requires_uncertainties():
    store = make_store(weak_caveat=True)
    args = good(sections=[section("s1", "D3"), section("s2", "D1", depends_on=["s1"])])
    assert any("excerpt-only or that carry a caveat (D3)" in e for e in check(args, store).errors)


def test_unused_weak_discoveries_do_not_force_uncertainties():
    assert check(good()).errors == []  # D3 is excerpt-only but not used


def test_enrichment_leads_must_name_a_real_section():
    lead = {"section_id": "s9", "lead": "Search the harbour archive.", "why": "It may hold the logbooks."}
    assert check(good(enrichment_leads=[lead])).errors == ["An enrichment lead refers to unknown section 's9'."]


def test_enrichment_leads_need_a_lead_and_a_reason():
    lead = {"section_id": "s1", "lead": "", "why": "x"}
    assert check(good(enrichment_leads=[lead])).errors == ["Every enrichment lead needs both a lead and a reason."]


def test_enrichment_leads_are_optional_by_construction():
    lead = {"section_id": "s1", "lead": "Search the harbour archive.", "why": "It may hold the logbooks."}
    with_leads, without = good(enrichment_leads=[lead]), good()
    assert check(with_leads).errors == [] and check(without).errors == []
    # A section cannot name a lead: leads have no IDs, so an unknown reference is just an error.
    bad = copy.deepcopy(with_leads)
    bad["sections"][1]["depends_on"] = ["lead1"]
    assert "Section 's2' depends on unknown section 'lead1'." in check(bad).errors


def test_all_errors_are_reported_at_once():
    args = good(subject="", sections=[section("s1"), section("s2", "D9", depends_on=["s5"])])
    assert len(check(args).errors) >= 4
