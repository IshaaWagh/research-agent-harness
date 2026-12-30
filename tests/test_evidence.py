"""Tests for the evidence check: proposed discoveries against the text the tools returned.

The checks run inside the application's DiscoveryStore, so these tests propose
discoveries to a store, as the record_discovery tool does."""

import pytest
from fake_model import discovery
from pydantic import ValidationError

from questbunny_harness.evidence import normalize, quote_in, quote_parts
from questbunny_harness.schemas import MAX_DISCOVERIES, Discovery
from questbunny_harness.trail import ResearchTrail

READ_ID = "W111111"
EXCERPT_ID = "W222222"
PAGE = (
    "By the 1890s, engineers floated the entire lens assembly on a circular trough of mercury. "
    "It worked to speed things up, but it also created a new problem: toxicity.\n\n"
    "Keepers were constantly exposed to elemental mercury, which can lead to poisoning."
)
EXCERPT = (
    "# Heroines of the Hudson [...] Women keepers in the 19th century were remarkable for many reasons. "
    "Foremost, they were the first female federal government employees to serve in a non-clerical capacity."
)


def trail_with_sources() -> ResearchTrail:
    trail = ResearchTrail(search_fn=None, read_fn=None)
    read = trail._source(READ_ID, "https://example.org/lens", "Lens history")
    read.excerpts.append("Engineers floated the lens on mercury.")
    read.page_text = PAGE
    trail._source(EXCERPT_ID, "https://example.org/women", "Heroines").excerpts.append(EXCERPT)
    return trail


def check(*discoveries):
    """Propose each discovery in order. Returns the store (accepted, rejected, verified, ...)."""
    store = trail_with_sources().discoveries
    for fields in discoveries:
        store.propose(Discovery(**fields))
    return store


# --- Sorting into verified, excerpt only and rejected ---


def test_quote_from_a_read_page_is_verified():
    reviewed = check(discovery(READ_ID, "engineers floated the entire lens assembly on a circular trough of mercury"))
    [item] = reviewed.accepted
    assert (item.status, item.url, item.title) == ("verified", "https://example.org/lens", "Lens history")
    assert reviewed.rejected == []


def test_quote_found_only_in_a_search_excerpt_is_excerpt_only():
    reviewed = check(discovery(EXCERPT_ID, "they were the first female federal government employees"))
    assert [item.status for item in reviewed.accepted] == ["excerpt_only"]


def test_read_page_quote_taken_from_its_excerpt_is_excerpt_only():
    reviewed = check(discovery(READ_ID, "Engineers floated the lens on mercury."))
    assert [item.status for item in reviewed.accepted] == ["excerpt_only"]


def test_unknown_source_is_rejected():
    reviewed = check(discovery("W999999", "engineers floated the entire lens assembly on mercury"))
    [rejected] = reviewed.rejected
    assert "did not come from any search result or page" in rejected.reason
    assert reviewed.accepted == []


def test_quote_not_in_the_source_is_rejected():
    reviewed = check(discovery(READ_ID, "keepers went mad from the mercury vapour every winter"))
    [rejected] = reviewed.rejected
    assert rejected.reason == f"The quote was not found in the page that was read or its search excerpts for {READ_ID}."


def test_quote_not_in_an_unread_source_says_so():
    reviewed = check(discovery(EXCERPT_ID, "women keepers were paid more than men in every station"))
    assert reviewed.rejected[0].reason.endswith(f"not found in its search excerpts for {EXCERPT_ID}.")


def test_quote_from_a_different_source_is_rejected():
    # Real words, but credited to the wrong source.
    reviewed = check(discovery(EXCERPT_ID, "engineers floated the entire lens assembly on a circular trough"))
    assert len(reviewed.rejected) == 1


def test_paraphrase_is_not_evidence():
    reviewed = check(discovery(READ_ID, "engineers put the whole lens assembly on a ring of mercury"))
    assert len(reviewed.rejected) == 1


def test_too_short_quote_is_rejected():
    reviewed = check(discovery(READ_ID, "a new problem: toxicity"))
    assert "shorter than 6 words" in reviewed.rejected[0].reason


def test_source_id_with_spaces_is_still_found():
    reviewed = check(discovery(f" {READ_ID} ", "engineers floated the entire lens assembly on a circular trough"))
    assert [item.status for item in reviewed.accepted] == ["verified"]


def test_order_of_accepted_discoveries_is_kept():
    reviewed = check(
        discovery(EXCERPT_ID, "the first female federal government employees", headline="Aaa", claim="Women first."),
        discovery(READ_ID, "Keepers were constantly exposed to elemental mercury", headline="Bbb"),
    )
    assert [item.discovery.headline for item in reviewed.accepted] == ["Aaa", "Bbb"]
    assert (len(reviewed.verified), len(reviewed.excerpt_only)) == (1, 1)


# --- Duplicates ---


def test_same_quote_from_the_same_source_is_a_duplicate():
    quote = "Keepers were constantly exposed to elemental mercury"
    reviewed = check(
        discovery(READ_ID, quote, headline="First", claim="Keepers breathed mercury."),
        discovery(READ_ID, quote, headline="Second", claim="A totally different way of putting it."),
    )
    assert [item.discovery.headline for item in reviewed.accepted] == ["First"]
    assert reviewed.rejected[0].reason == "Duplicate of 'First': it uses the same quote."


def test_quote_inside_an_earlier_quote_is_a_duplicate():
    reviewed = check(
        discovery(READ_ID, "Keepers were constantly exposed to elemental mercury, which can lead to poisoning",
                  headline="Long", claim="Mercury exposure could poison keepers."),
        discovery(READ_ID, "were constantly exposed to elemental mercury", headline="Short",
                  claim="Quite another sentence about lenses and rotation."),
    )
    assert "Duplicate of 'Long'" in reviewed.rejected[0].reason


def test_same_claim_from_another_source_is_a_duplicate():
    claim = "Lighthouse lenses floated on pools of mercury."
    reviewed = check(
        discovery(READ_ID, "engineers floated the entire lens assembly on a circular trough", claim=claim),
        discovery(EXCERPT_ID, "the first female federal government employees", claim=claim + "!"),
    )
    assert "it makes the same claim" in reviewed.rejected[0].reason


def test_different_discoveries_are_both_kept():
    reviewed = check(
        discovery(READ_ID, "engineers floated the entire lens assembly", claim="Lenses floated on mercury."),
        discovery(READ_ID, "Keepers were constantly exposed to elemental mercury", claim="Keepers risked poisoning."),
    )
    assert len(reviewed.accepted) == 2


def test_a_rejected_discovery_cannot_make_a_later_one_a_duplicate():
    claim = "Lenses floated on mercury."
    reviewed = check(
        discovery(READ_ID, "words that are nowhere in the page at all", claim=claim, headline="Bad"),
        discovery(READ_ID, "engineers floated the entire lens assembly", claim=claim, headline="Good"),
    )
    assert [item.discovery.headline for item in reviewed.accepted] == ["Good"]


# --- Matching rules ---


@pytest.mark.parametrize(
    "quote",
    [
        "ENGINEERS FLOATED THE ENTIRE LENS ASSEMBLY",  # case
        "engineers   floated\nthe entire lens assembly",  # whitespace
        '"engineers floated the entire lens assembly"',  # wrapping quotes
    ],
)
def test_matching_ignores_case_spacing_and_wrapping_quotes(quote):
    assert quote_in(quote, PAGE)


def test_curly_quotes_and_dashes_match_straight_ones():
    text = "The keeper\u2019s log said \u201cno light\u201d \u2014 then nothing more was written."
    assert quote_in("the keeper's log said \"no light\" - then nothing more", text)


def test_markdown_symbols_in_excerpts_are_ignored():
    assert quote_in("Heroines of the Hudson", EXCERPT)
    assert quote_in("**Heroines** of the Hudson", EXCERPT)


@pytest.mark.parametrize("gap", ["...", "\u2026", " [...] ", "...."])
def test_ellipsis_joins_parts_that_appear_in_order(gap):
    quote = f"engineers floated the entire lens{gap}it also created a new problem"
    assert quote_in(quote, PAGE)


def test_ellipsis_parts_out_of_order_do_not_match():
    assert not quote_in("it also created a new problem ... engineers floated the entire lens", PAGE)


def test_quote_across_an_excerpt_gap_matches_with_an_ellipsis():
    assert quote_in("Heroines of the Hudson [...] Women keepers in the 19th century", EXCERPT)


def test_empty_text_never_matches():
    assert not quote_in("anything at all here", "")


def test_quote_parts_and_normalize():
    assert quote_parts('  "One two ... three \u2026 four"  ') == ["one two", "three", "four"]
    assert normalize("A\u00a0B\t\tC") == "a b c"  # non-breaking space becomes a space


# --- Schema ---


def test_report_rejects_unknown_kinds_and_short_quotes():
    with pytest.raises(ValidationError):
        Discovery(**discovery(READ_ID, "a long enough quote for the schema", kind="gossip"))
    with pytest.raises(ValidationError):
        Discovery(**discovery(READ_ID, "too short"))


def test_store_stops_at_the_discovery_limit():
    store = trail_with_sources().discoveries
    quotes = [
        "engineers floated the entire lens assembly on a circular trough of mercury",
        "it also created a new problem: toxicity",
        "Keepers were constantly exposed to elemental mercury",
        "elemental mercury, which can lead to poisoning",
        "By the 1890s, engineers floated the entire lens assembly",
        "It worked to speed things up, but it also created a new problem",
    ]
    claims = [
        "Lens assemblies floated on a trough of liquid mercury.",
        "Floating the lens sped the rotation up but brought toxicity.",
        "Keepers breathed elemental mercury vapour while on watch.",
        "Mercury exposure could poison the people who tended the light.",
        "Engineers of the 1890s changed how heavy lenses were turned.",
        "A faster lens mechanism came with a new health problem.",
    ]
    for number, (quote, claim) in enumerate(zip(quotes, claims)):
        result = store.propose(Discovery(**discovery(READ_ID, quote, claim=claim, headline=f"Headline {number}")))
        assert result["status"] == "recorded", result
    assert len(quotes) == MAX_DISCOVERIES
    seventh = store.propose(Discovery(**discovery(READ_ID, quotes[0], claim="A seventh and entirely different claim.")))
    assert seventh["status"] == "limit_reached"
    assert len(store.accepted) == MAX_DISCOVERIES
