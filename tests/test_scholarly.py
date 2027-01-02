"""Scholarly search (a fake OpenAlex), and how abstracts count as evidence."""

import httpx2
import pytest
from fake_model import discovery, outline, record, section, tool_request
from fake_research import fake_trail
from test_research_loop import CHECKED, VALID, run

from questbunny_harness import web_search
from questbunny_harness.outline import validate_outline
from questbunny_harness.schemas import Discovery, Outline
from questbunny_harness.scholarly_search import LOOSE_NOTE, MAX_ABSTRACT_CHARS, abstract_text, search_scholarly
from questbunny_harness.trace import print_result
from questbunny_harness.web_search import source_id_for

ABSTRACT = (
    "We measured mercury vapour in a lighthouse whose lens floats on a mercury bath and found that "
    "levels rose above the recommended limit whenever the lens room was heated and closed."
)
DOI = "https://doi.org/10.1000/mercury"
OPEN = "https://repo.example.org/mercury"
PAPER_ID = source_id_for(DOI)
QUOTE = "levels rose above the recommended limit whenever the lens room was heated"


def inverted(text):
    index = {}
    for position, word in enumerate(text.split()):
        index.setdefault(word, []).append(position)
    return index


def work(doi=DOI, abstract=ABSTRACT, open_url=OPEN, **fields):
    return {
        "id": "https://openalex.org/W1", "doi": doi, "display_name": "Mercury in a lighthouse",
        "publication_year": 1988, "type": "article", "cited_by_count": 7,
        "abstract_inverted_index": inverted(abstract) if abstract else None,
        "primary_location": {"landing_page_url": doi, "source": {"display_name": "Environmental Research"}},
        "best_oa_location": {"landing_page_url": open_url} if open_url else None,
        "authorships": [{"author": {"display_name": n}} for n in ("C. van Netten", "K. Teschke", "A. Third")],
        **fields,
    }


@pytest.fixture
def openalex(monkeypatch):
    """`replies` holds one list of works (or an error status) per request, in order."""
    class Fake:
        replies, requests = [], []

    fake = Fake()
    fake.replies, fake.requests = [], []

    def answer(request):
        assert request.url.host == "api.openalex.org"
        fake.requests.append(request)
        reply = fake.replies.pop(0)
        if isinstance(reply, int):
            return httpx2.Response(reply, text="no")
        return httpx2.Response(200, json={"results": reply})

    monkeypatch.setattr(web_search, "_transport", httpx2.MockTransport(answer))
    return fake


def paper_trail(**kwargs):
    reply = {"status": "ok", "provider_notes": [], "results": [{
        "source_id": PAPER_ID, "title": "Mercury in a lighthouse", "url": DOI, "domain": "doi.org",
        "abstract": ABSTRACT, "citation": "C. van Netten (1988)", "open_access_url": OPEN,
    }]}
    return fake_trail(scholarly_fn=lambda query: reply, **kwargs)


# --- The search itself ---


def test_abstract_is_rebuilt_in_order():
    assert abstract_text({"the": [0, 2], "sea": [3], "by": [1]}) == "the by the sea"
    assert abstract_text(None) == ""


def test_a_paper_is_returned_with_its_abstract_and_citation(openalex):
    openalex.replies = [[work()]]
    out = search_scholarly("lighthouse mercury")
    [paper] = out["results"]
    assert out["status"] == "ok" and out["provider_notes"] == []
    assert (paper["source_id"], paper["url"], paper["abstract"]) == (PAPER_ID, DOI, ABSTRACT)
    assert paper["citation"] == "C. van Netten, K. Teschke et al. (1988), Environmental Research"
    assert paper["open_access_url"] == OPEN
    [request] = openalex.requests
    assert request.url.params["filter"] == (
        "title_and_abstract.search:lighthouse mercury,has_abstract:true,is_retracted:false")
    assert "api_key" not in request.url.params


def test_full_text_is_searched_only_when_nothing_else_matches(openalex):
    openalex.replies = [[], [work()]]
    out = search_scholarly("lighthouse mercury poisoning madness")
    assert len(out["results"]) == 1 and out["provider_notes"] == [LOOSE_NOTE]
    assert openalex.requests[1].url.params["search"] == "lighthouse mercury poisoning madness"


def test_no_papers_is_not_an_error(openalex):
    openalex.replies = [[], []]
    out = search_scholarly("zzz")
    assert out["status"] == "no_match" and out["provider_notes"] == []


def test_a_query_cannot_change_the_filter(openalex):
    openalex.replies = [[work()]]
    search_scholarly('keepers,is_retracted:true|"women"')
    assert openalex.requests[0].url.params["filter"].count(",") == 2
    assert openalex.requests[0].url.params["filter"].endswith(",has_abstract:true,is_retracted:false")


def test_unusable_papers_are_dropped_and_missing_details_are_fine(openalex):
    bare = work(doi=None, open_url=None, authorships=[], publication_year=None, primary_location=None)
    openalex.replies = [[work(abstract=None), work(abstract="Too short."), bare, work(), work()]]
    results = search_scholarly("x")["results"]
    assert [r["url"] for r in results] == ["https://openalex.org/W1", DOI]  # and the repeat is merged
    assert results[0]["citation"] == "" and "open_access_url" not in results[0]


def test_pdfs_are_not_offered_and_long_abstracts_are_cut(openalex):
    openalex.replies = [[work(open_url="https://x.org/a.PDF", abstract="word " * 2000)]]
    [paper] = search_scholarly("x")["results"]
    assert "open_access_url" not in paper
    assert len(paper["abstract"]) == MAX_ABSTRACT_CHARS + 4


def test_key_is_sent_but_never_shown(openalex, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "oa-secret")
    openalex.replies = [401]
    out = search_scholarly("x")
    assert openalex.requests[0].url.params["api_key"] == "oa-secret"
    assert out["status"] == "error" and "oa-secret" not in str(out)


def test_used_up_budget_is_explained(openalex):
    openalex.replies = [429]
    assert "free daily budget" in search_scholarly("x")["message"]


def test_empty_query_makes_no_request(openalex):
    assert search_scholarly(" ,: ")["status"] == "error" and openalex.requests == []


# --- In the trail ---


def test_papers_share_the_search_limit_and_become_leads():
    trail = paper_trail(max_searches=2)
    trail.search("octopus")
    assert trail.search_scholarly("octopus")["status"] == "ok"  # another place, so not a duplicate
    assert trail.search_scholarly("mercury lamps")["status"] == "limit_reached"
    assert trail.lead_for(DOI) and trail.lead_for(OPEN)
    assert "2. search 'octopus' in papers" in trail.summary()[1]


def test_a_repeated_paper_search_is_refused():
    trail = paper_trail()
    trail.search_scholarly("lighthouse mercury")
    assert trail.search_scholarly("mercury lighthouse")["status"] == "duplicate"


def test_paper_search_waits_for_a_plan():
    assert paper_trail(require_plan=True).search_scholarly("x")["status"] == "plan_required"


# --- As evidence ---


def propose(trail, quote=QUOTE, **fields):
    return trail.discoveries.propose(Discovery(**discovery(PAPER_ID, quote, **fields)))


def test_a_quote_from_an_abstract_is_abstract_only_until_the_page_is_read():
    trail = paper_trail()
    trail.search_scholarly("mercury")
    reply = propose(trail)
    assert reply["evidence"] == "abstract_only" and "what the study reports" in reply["message"]
    trail.sources[PAPER_ID].page_text = ABSTRACT
    assert trail.discoveries.accepted[0].status == "verified"


def test_a_quote_missing_from_the_abstract_is_rejected():
    trail = paper_trail()
    trail.search_scholarly("mercury")
    reply = propose(trail, quote="keepers went mad because of the mercury they breathed")
    assert reply["status"] == "rejected" and "its abstract" in reply["reason"]


def test_an_outline_on_abstracts_needs_uncertainties_and_warns():
    trail = paper_trail()
    trail.search_scholarly("mercury")
    propose(trail)
    propose(trail, quote="a lighthouse whose lens floats on a mercury bath",
            headline="Floating lens", claim="Some lenses float on liquid metal.")
    parts = [section("s1", "D1"), section("s2", "D2")]
    bare = validate_outline(Outline(**outline(*parts)), trail.discoveries)
    assert any("abstract-only" in e and "D1, D2" in e for e in bare.errors)
    named = validate_outline(Outline(**outline(*parts, uncertainties=["Only abstracts were read."])), trail.discoveries)
    assert named.errors == [] and "rests on paper abstracts" in named.warnings[0]


def test_the_agent_can_use_papers_end_to_end(capsys):
    trail = paper_trail()
    second = record(PAPER_ID, "a lighthouse whose lens floats on a mercury bath", "d2",
                    headline="Floating lens", claim="Some lenses float on liquid metal.")
    run([tool_request("search_scholarly", {"query": "mercury"}), record(PAPER_ID, QUOTE, "d1"), second, VALID, CHECKED], trail)
    result = trail.finish_state.result
    assert result.status == "complete"
    assert result.model_dump(by_alias=True)["sources"][0]["citation"] == "C. van Netten (1988)"
    print_result(result)
    out = capsys.readouterr().out
    assert "(0 verified, 2 abstract only, 0 excerpt only, 0 rejected)" in out
    assert "evidence: paper abstract only" in out and "paper:    C. van Netten (1988)" in out


# --- Caveats ---


@pytest.mark.parametrize("text", ["None", "none.", " N/A ", "No caveats", "-", ""])
def test_a_caveat_that_says_none_is_empty(text):
    assert Discovery(**discovery("W1", QUOTE, caveat=text)).caveat == ""


def test_real_caveats_are_kept():
    text = "None of the letters survive."
    assert Discovery(**discovery("W1", QUOTE, caveat=text)).caveat == text
