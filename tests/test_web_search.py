"""Offline tests for search_web. A fake transport stands in for Tavily and Marginalia."""

import json

import httpx2
import pytest

from questbunny_harness import web_search
from questbunny_harness.web_search import (
    UNTRUSTED_NOTICE,
    normalize_domain,
    normalize_url,
    search,
    search_web,
)

TAVILY_KEY = "tvly-test-secret-123"


def tavily_item(url, title="T", content="Tavily text"):
    return {"url": url, "title": title, "content": content, "score": 0.9}


def marginalia_item(url, title="M", description="Marginalia text"):
    return {"url": url, "title": title, "description": description}


class FakeProviders:
    """Answers like the real APIs and records every request."""

    def __init__(self, tavily=None, marginalia=None):
        # Each is a list of results, an (http_status, body_text) tuple or an exception.
        self.tavily = tavily if tavily is not None else []
        self.tavily_seeds = []  # reply to a search limited to several domains
        self.marginalia = marginalia if marginalia is not None else []
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if request.url.host == "api.tavily.com":
            body = json.loads(request.content)
            reply = self.tavily_seeds if len(body.get("include_domains", [])) > 1 else self.tavily
        elif request.url.host == "api2.marginalia-search.com":
            reply = self.marginalia
        else:
            raise AssertionError(f"unexpected host {request.url.host}")
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, tuple):
            return httpx2.Response(reply[0], text=reply[1])
        return httpx2.Response(200, json={"results": reply})

    def to(self, host):
        return [r for r in self.requests if r.url.host == host]

    def tavily_bodies(self):
        return [json.loads(r.content) for r in self.to("api.tavily.com")]

    def tavily_body(self):
        (body,) = self.tavily_bodies()
        return body


@pytest.fixture
def providers(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", TAVILY_KEY)
    fake = FakeProviders()
    monkeypatch.setattr(web_search, "_transport", httpx2.MockTransport(fake))
    return fake


def write_seeds(domains):
    web_search.SEEDS_PATH.write_text(
        json.dumps({"domains": [{"domain": d, "source": "test", "reason": "test"} for d in domains]}),
        encoding="utf-8",
    )


# --- Requests sent to each provider ---


def test_wide_search_asks_both_providers(providers):
    search_web("lighthouse keepers")
    tavily = providers.to("api.tavily.com")[0]
    marginalia = providers.to("api2.marginalia-search.com")[0]

    assert tavily.method == "POST"
    assert tavily.headers["Authorization"] == f"Bearer {TAVILY_KEY}"
    body = providers.tavily_body()
    assert body["query"] == "lighthouse keepers"
    assert body["search_depth"] == "basic"
    assert "include_domains" not in body  # no seeds approved yet

    assert marginalia.method == "GET"
    assert marginalia.headers["API-Key"] == "public"
    assert marginalia.url.params["query"] == "lighthouse keepers"
    assert marginalia.url.params["dc"] == "1"


def test_personal_marginalia_key_is_used_when_set(providers, monkeypatch):
    monkeypatch.setenv("MARGINALIA_API_KEY", "my-key")
    search_web("x")
    assert providers.to("api2.marginalia-search.com")[0].headers["API-Key"] == "my-key"


def test_seeds_add_a_separate_seed_limited_search(providers):
    write_seeds(["folklore.org", "https://www.textfiles.com/", "folklore.org", "not a domain"])
    search_web("early computers")
    general, seeded = sorted(providers.tavily_bodies(), key=lambda b: "include_domains" in b)

    assert "include_domains" not in general
    assert seeded["include_domains"] == ["folklore.org", "textfiles.com"]  # cleaned, no repeats
    assert seeded["include_domains_mode"] == "restrict"
    for body in (general, seeded):  # same credit-saving settings for both
        assert body["search_depth"] == "basic"
        assert body["max_results"] == web_search.RESULTS_PER_PROVIDER
    assert len(providers.to("api2.marginalia-search.com")) == 1


def test_no_seeds_means_one_tavily_search(providers):
    search_web("x")
    assert len(providers.to("api.tavily.com")) == 1


def test_seed_list_is_capped_at_tavilys_limit(providers):
    many = [f"site{i}.org" for i in range(web_search.TAVILY_MAX_DOMAINS + 50)]
    search("x", use_marginalia=False, seed_domains=many)
    seeded = [b for b in providers.tavily_bodies() if "include_domains" in b][0]
    assert len(seeded["include_domains"]) == web_search.TAVILY_MAX_DOMAINS


def test_three_searches_are_merged_with_their_strategy(providers):
    providers.tavily = [tavily_item("https://general.com/a", "G1"), tavily_item("https://www.folklore.org/x/")]
    providers.tavily_seeds = [tavily_item("https://folklore.org/x", "S1"), tavily_item("https://textfiles.com/b", "S2")]
    providers.marginalia = [marginalia_item("https://small.net/p", "M1")]
    result = search("x", seed_domains=["folklore.org", "textfiles.com"])

    found = {r["domain"]: r["found_by"] for r in result["results"]}
    assert found == {
        "general.com": ["tavily"],
        # Same page from two searches, kept once. Seeds saw it first (its 1st result, general's 2nd).
        "folklore.org": ["tavily_seeds", "tavily"],
        "small.net": ["marginalia"],
        "textfiles.com": ["tavily_seeds"],
    }
    # Interleaved in a fixed order: general, seeds, small web.
    assert [r["domain"] for r in result["results"]] == ["general.com", "folklore.org", "small.net", "textfiles.com"]
    assert [r["seed_domain"] for r in result["results"]] == [False, True, False, True]


def test_seed_search_failure_keeps_other_results(providers):
    providers.tavily = [tavily_item("https://general.com")]
    providers.tavily_seeds = (429, "slow down")
    result = search("x", use_marginalia=False, seed_domains=["a.org", "b.org"])
    assert result["status"] == "ok"
    assert result["provider_notes"] == [
        "Tavily (seed sites): the rate limit was reached; try again in a minute (HTTP 429)."
    ]


def test_missing_tavily_key_is_reported_once_with_seeds(providers, monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY")
    providers.marginalia = [marginalia_item("https://b.org")]
    result = search("x", seed_domains=["a.org", "c.org"])
    assert providers.to("api.tavily.com") == []
    assert result["provider_notes"] == ["Tavily: skipped because TAVILY_API_KEY is not set."]


def test_site_search_ignores_seeds(providers):
    write_seeds(["folklore.org", "textfiles.com"])
    search_web("x", site="example.org")
    assert providers.tavily_body()["include_domains"] == ["example.org"]


def test_site_search_restricts_tavily_and_skips_marginalia(providers):
    search_web("keeper diaries", site="https://www.Example.org/some/page")
    body = providers.tavily_body()
    assert body["include_domains"] == ["example.org"]
    assert body["include_domains_mode"] == "restrict"
    assert providers.to("api2.marginalia-search.com") == []


@pytest.mark.parametrize("site", ["localhost", "127.0.0.1", "not a domain", "a..b", "-x.com"])
def test_invalid_site_is_refused_without_any_request(providers, site):
    result = search_web("x", site=site)
    assert result["status"] == "error"
    assert "not a valid domain" in result["message"]
    assert providers.requests == []


def test_empty_query_is_refused_without_any_request(providers):
    assert search_web("   ")["status"] == "error"
    assert providers.requests == []


# --- Results ---


def test_results_are_normalized_and_interleaved(providers):
    providers.tavily = [tavily_item("https://a.com/1", "A1"), tavily_item("https://a.com/2", "A2")]
    providers.marginalia = [marginalia_item("https://www.b.org/x", "B1")]
    result = search_web("x")

    assert result["status"] == "ok"
    assert result["notice"] == UNTRUSTED_NOTICE
    assert [r["title"] for r in result["results"]] == ["A1", "B1", "A2"]
    first = result["results"][1]
    assert first["domain"] == "b.org"
    assert first["found_by"] == ["marginalia"]
    assert first["excerpt"] == "Marginalia text"
    assert first["source_id"].startswith("W") and len(first["source_id"]) == 7


def test_same_page_from_both_providers_is_merged(providers):
    providers.tavily = [tavily_item("https://www.site.com/page/", content="short")]
    providers.marginalia = [marginalia_item("https://site.com/page?utm_source=x", description="a longer excerpt")]
    results = search_web("x")["results"]

    assert len(results) == 1
    assert results[0]["found_by"] == ["tavily", "marginalia"]
    assert results[0]["excerpt"] == "a longer excerpt"
    assert results[0]["url"] == "https://www.site.com/page/"  # the first URL seen is kept


def test_source_ids_are_stable(providers):
    providers.tavily = [tavily_item("https://a.com/1")]
    first = search_web("x")["results"][0]["source_id"]
    second = search_web("y")["results"][0]["source_id"]
    assert first == second


def test_non_web_urls_are_dropped(providers):
    providers.tavily = [tavily_item("javascript:alert(1)"), tavily_item("ftp://a.com/f"), tavily_item("")]
    assert search_web("x")["status"] == "no_match"


def test_long_excerpts_are_cut(providers):
    providers.tavily = [tavily_item("https://a.com", content="word " * 1000)]
    excerpt = search_web("x")["results"][0]["excerpt"]
    assert len(excerpt) <= web_search.MAX_EXCERPT_CHARS + 4
    assert excerpt.endswith(" ...")


def test_seed_results_are_marked(providers):
    write_seeds(["folklore.org"])
    providers.tavily = [tavily_item("https://www.folklore.org/a"), tavily_item("https://other.com")]
    results = search_web("x")["results"]
    assert [r["seed_domain"] for r in results] == [True, False]


# --- Failures ---


def test_marginalia_rate_limit_still_returns_tavily_results(providers):
    providers.tavily = [tavily_item("https://a.com")]
    providers.marginalia = (429, "QPM Limit Exceeded")
    result = search_web("x")
    assert result["status"] == "ok"
    assert len(result["results"]) == 1
    assert result["provider_notes"] == ["Marginalia: the rate limit was reached; try again in a minute (HTTP 429)."]


def test_missing_tavily_key_still_returns_marginalia_results(providers, monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY")
    providers.marginalia = [marginalia_item("https://b.org")]
    result = search_web("x")
    assert result["status"] == "ok"
    assert providers.to("api.tavily.com") == []
    assert "TAVILY_API_KEY is not set" in result["provider_notes"][0]


@pytest.mark.parametrize(
    ("status", "words"),
    [(401, "key was rejected"), (432, "usage limit"), (500, "had a problem"), (400, "request failed")],
)
def test_provider_errors_are_explained(providers, status, words):
    providers.tavily = (status, f"error mentioning {TAVILY_KEY}")
    providers.marginalia = (429, "QPM Limit Exceeded")
    result = search_web("x")
    assert result["status"] == "error"
    assert words in result["message"]
    assert TAVILY_KEY not in json.dumps(result)


def test_timeout_and_connection_failures_are_reported(providers):
    providers.tavily = httpx2.ReadTimeout("slow")
    providers.marginalia = httpx2.ConnectError("down")
    result = search_web("x")
    assert result["status"] == "error"
    assert "no response within 15 seconds" in result["message"]
    assert "could not connect (ConnectError)" in result["message"]


def test_non_json_reply_is_reported(providers):
    providers.tavily = (200, "<html>maintenance</html>")
    providers.marginalia = []
    result = search_web("x")
    assert result["provider_notes"] == ["Tavily: returned a response that is not JSON."]


def test_tests_cannot_reach_the_real_internet():
    with pytest.raises(AssertionError, match="Unexpected real request"):
        search("x", use_tavily=False)


# --- Helpers ---


def test_normalize_url():
    assert normalize_url("https://WWW.A.com/x/?utm_medium=y&id=2#top") == "//a.com/x?id=2"
    assert normalize_url("http://a.com/x") == normalize_url("https://a.com/x/")


@pytest.mark.parametrize(
    ("value", "expected"),
    [("Example.org", "example.org"), ("https://www.a.co.uk/x", "a.co.uk"), ("a.com/path", "a.com"),
     ("192.168.0.1", None), ("", None), ("http://[::1]/", None)],
)
def test_normalize_domain(value, expected):
    assert normalize_domain(value) == expected


def test_tool_is_usable_by_langchain():
    from langchain_core.tools import tool

    wrapped = tool(search_web)
    assert wrapped.name == "search_web"
    assert set(wrapped.args) == {"query", "site"}
