"""A research trail with canned search results and pages. It makes no network calls."""

from questbunny_harness.trail import ResearchTrail
from questbunny_harness.web_search import UNTRUSTED_NOTICE, source_id_for

OCTOPUS_URL = "https://en.wikipedia.org/wiki/Octopus"
JOURNAL_URL = "https://journal.example.org/octopus-arms"
OCTOPUS_ID = source_id_for(OCTOPUS_URL)
EXCERPT = "Two-thirds of an octopus's neurons are in its arms."
PAGE_TEXT = "The arms can act with some independence from the brain."

# Two distinct discoveries a scripted model can record. D1 is quoted from the page
# (verified once the page is read); D2 only from the search excerpt.
PAGE_FIELDS = {"headline": "Arms act alone", "claim": "The arms can move without the brain's direction."}
EXCERPT_FIELDS = {"headline": "Neurons in the arms", "claim": "Two-thirds of the neurons are in the arms."}


class CannedSearch:
    def __init__(self):
        self.calls = []

    def __call__(self, query, site=""):
        self.calls.append((query, site))
        if "nothing" in query:
            return {"status": "no_match", "query": query, "notice": UNTRUSTED_NOTICE, "provider_notes": [], "results": []}
        return {
            "status": "ok",
            "query": query,
            "notice": UNTRUSTED_NOTICE,
            "provider_notes": [],
            "results": [{
                "source_id": source_id_for(OCTOPUS_URL),
                "title": "Octopus - Wikipedia",
                "url": OCTOPUS_URL,
                "domain": "en.wikipedia.org",
                "excerpt": EXCERPT,
                "found_by": ["tavily"],
                "seed_domain": False,
            }],
        }


class CannedRead:
    def __init__(self):
        self.calls = []

    def __call__(self, url, known_urls=None):
        self.calls.append(url)
        return {
            "status": "ok",
            "source_id": source_id_for(url),
            "url": url,
            "final_url": url,
            "title": "Octopus",
            "text": PAGE_TEXT,
            "text_truncated": False,
            "extracted_from": "article",
            "leads": [{"url": JOURNAL_URL, "text": "a study of octopus arms"}],
            "notice": UNTRUSTED_NOTICE,
        }


def fake_trail(budget=None, **kwargs) -> ResearchTrail:
    return ResearchTrail(search_fn=CannedSearch(), read_fn=CannedRead(), budget=budget, **kwargs)
