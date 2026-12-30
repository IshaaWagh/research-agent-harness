"""Tests for the discovery store: what the record_discovery tool does with a proposal."""

from concurrent.futures import ThreadPoolExecutor

from fake_model import discovery

from questbunny_harness.discoveries import EXCERPT_ONLY_HINT
from questbunny_harness.schemas import Discovery
from questbunny_harness.trail import ResearchTrail

PAGE_ID, EXCERPT_ID = "W111111", "W222222"
SENTENCES = [f"Sentence number {n} says something entirely different about lighthouse keepers." for n in range(10)]
PAGE = " ".join(SENTENCES)
EXCERPT = "A short excerpt that mentions the Smalls lighthouse and its two keepers in the winter of 1801."


def make_trail():
    trail = ResearchTrail(search_fn=None, read_fn=None)
    page = trail._source(PAGE_ID, "https://www.example.org/page", "A page")
    page.page_text = PAGE
    trail._source(EXCERPT_ID, "https://other.net/post", "A post").excerpts.append(EXCERPT)
    return trail


def propose(store, source_id, quote, **fields):
    return store.propose(Discovery(**discovery(source_id, quote, **fields)))


def test_accepted_discovery_gets_an_application_id_and_status():
    store = make_trail().discoveries

    first = propose(store, PAGE_ID, SENTENCES[0], headline="First", claim="Claim about the first sentence here.")
    second = propose(store, EXCERPT_ID, "mentions the Smalls lighthouse and its two keepers in the winter of 1801",
                     headline="Second", claim="A claim about the Smalls keepers in 1801.")

    assert first == {
        "status": "recorded", "discovery_id": "D1", "evidence": "verified",
        "discoveries_recorded": 1, "slots_left": 5,
    }
    assert (second["discovery_id"], second["evidence"], second["message"]) == ("D2", "excerpt_only", EXCERPT_ONLY_HINT)
    assert [(item.id, item.status) for item in store.accepted] == [("D1", "verified"), ("D2", "excerpt_only")]
    assert store.get("D2").url == "https://other.net/post"
    assert store.get("D9") is None


def test_rejection_explains_why_and_is_kept_but_not_recorded():
    store = make_trail().discoveries

    result = propose(store, PAGE_ID, "words that appear nowhere in the page text at all")

    assert result["status"] == "rejected"
    assert result["reason"].startswith("The quote was not found in the page that was read")
    assert "Fix the quote" in result["message"] and result["slots_left"] == 6
    assert store.accepted == []
    assert [item.reason for item in store.rejected] == [result["reason"]]
    # The next proposal still gets D1: rejected proposals use no ID.
    assert propose(store, PAGE_ID, SENTENCES[0])["discovery_id"] == "D1"


def test_unknown_source_is_rejected():
    result = propose(make_trail().discoveries, "W000000", SENTENCES[0])
    assert result["status"] == "rejected" and "did not come from any search result" in result["reason"]


def test_duplicate_points_to_the_existing_discovery():
    store = make_trail().discoveries
    propose(store, PAGE_ID, SENTENCES[0], headline="Original")

    again = propose(store, PAGE_ID, SENTENCES[0], headline="Same thing again", claim="Said some other way here.")

    assert again["status"] == "rejected" and again["existing_discovery_id"] == "D1"
    assert "Duplicate of 'Original'" in again["reason"]


def test_status_follows_the_sources_when_a_page_is_read_later():
    trail = make_trail()
    quote = "mentions the Smalls lighthouse and its two keepers in the winter of 1801"
    propose(trail.discoveries, EXCERPT_ID, quote)
    assert [item.status for item in trail.discoveries.accepted] == ["excerpt_only"]

    # The agent later reads that page: the same discovery is now verified, with no extra call.
    trail.sources[EXCERPT_ID].page_text = "Full article. " + EXCERPT + " More text."

    assert [item.status for item in trail.discoveries.accepted] == ["verified"]
    assert len(trail.discoveries.verified) == 1 and trail.discoveries.excerpt_only == []


def test_limit_stops_further_discoveries_without_calling_them_rejected():
    store = make_trail().discoveries
    store.max_discoveries = 2
    for n in range(2):
        propose(store, PAGE_ID, SENTENCES[n], headline=f"Headline {n}", claim=f"Entirely different claim number {'x' * n * 9}.")

    result = propose(store, PAGE_ID, SENTENCES[5], claim="A claim that is not like the others at all.")

    assert result["status"] == "limit_reached" and "Call finish" in result["message"]
    assert len(store.accepted) == 2 and store.rejected == []


def test_parallel_proposals_get_unique_ids_and_respect_the_limit():
    store = make_trail().discoveries
    claims = [
        "Apples were stored in the tower cellar over winter.",
        "Granite blocks were shipped from a quarry forty miles away.",
        "Harbour pilots refused to sail past the reef at night.",
        "A sextant found in the lamp room belonged to the first keeper.",
        "Whales were once hunted within sight of the rock.",
        "Kerosene replaced whale oil in the lamp in 1878.",
        "The tide could cut the island off for eleven days.",
        "Cormorants nested on the gallery railing each spring.",
        "Dense fog silenced the bell for most of a week.",
        "The ledger recorded every ship that passed after dark.",
    ]

    def go(n):
        return propose(store, PAGE_ID, SENTENCES[n], headline=f"Headline {n}", claim=claims[n])["status"]

    with ThreadPoolExecutor(max_workers=10) as pool:
        statuses = list(pool.map(go, range(10)))

    assert statuses.count("recorded") == 6 and statuses.count("limit_reached") == 4
    assert sorted(item.id for item in store.accepted) == [f"D{n}" for n in range(1, 7)]
