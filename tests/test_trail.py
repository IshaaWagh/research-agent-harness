"""Offline tests for the research trail: leads, limits and the record of each step."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from questbunny_harness import trail as trail_module
from questbunny_harness.trail import make_tools
from questbunny_harness.web_search import source_id_for

# These tests exercise limit handling with small limits; the real defaults are checked once below.
MAX_SEARCHES, MAX_READS = 4, 3


def ResearchTrail(*args, **kwargs):  # noqa: N802 - stands in for the class
    if not args:
        kwargs.setdefault("max_searches", MAX_SEARCHES)
        kwargs.setdefault("max_reads", MAX_READS)
    return trail_module.ResearchTrail(*args, **kwargs)


def result(url, title="T"):
    return {"source_id": source_id_for(url), "title": title, "url": url, "domain": "x", "excerpt": "e", "found_by": ["tavily"]}


class FakeSearch:
    def __init__(self, urls=("https://a.com/1", "https://b.org/2")):
        self.urls = list(urls)
        self.calls = []

    def __call__(self, query, site=""):
        self.calls.append((query, site))
        return {"status": "ok", "query": query, "provider_notes": [], "results": [result(u) for u in self.urls]}


class FakeRead:
    def __init__(self):
        self.pages = {}  # url -> dict(leads=[...], final_url=..., status=...)
        self.calls = []

    def __call__(self, url, known_urls=None):
        self.calls.append((url, known_urls))
        page = self.pages.get(url, {})
        if "delay" in page:
            time.sleep(page["delay"])
        if page.get("status") in ("error", "blocked"):
            return {"status": page["status"], "url": url, "message": page["message"]}
        return {
            "status": "ok",
            "source_id": source_id_for(url),
            "url": url,
            "final_url": page.get("final_url", url),
            "title": "Page",
            "text": "x" * 1234,
            "leads": [{"url": u, "text": f"link to {u}"} for u in page.get("leads", [])],
        }


@pytest.fixture
def search():
    return FakeSearch()


@pytest.fixture
def read():
    return FakeRead()


@pytest.fixture
def trail(search, read):
    return ResearchTrail(search_fn=search, read_fn=read)


# --- Searching ---


def test_defaults_match_the_agreed_limits():
    assert (trail_module.MAX_SEARCHES, trail_module.MAX_READS) == (8, 6)


def test_search_results_become_leads(trail, search):
    out = trail.search("lighthouses")
    assert out["status"] == "ok"
    assert out["searches_left"] == 3
    assert search.calls == [("lighthouses", "")]
    lead = trail.lead_for("https://a.com/1")
    assert lead.found_by == "search 1"
    assert lead.source_id == source_id_for("https://a.com/1")
    assert lead.label == "T"


def test_site_is_passed_through(trail, search):
    trail.search("keepers", site="example.org")
    assert search.calls == [("keepers", "example.org")]
    assert trail.steps[0].target == "'keepers' on example.org"


def test_search_limit_is_enforced_without_calling_search(trail, search):
    for i in range(MAX_SEARCHES):
        trail.search(f"q{i}")
    out = trail.search("one more")
    assert out["status"] == "limit_reached"
    assert "limit of 4 searches" in out["message"]
    assert len(search.calls) == MAX_SEARCHES
    assert len(trail.steps) == MAX_SEARCHES


def test_failed_searches_still_count(trail, search):
    search_error = {"status": "error", "message": "No search provider was available.", "results": []}
    failing = ResearchTrail(search_fn=lambda q, site="": search_error, read_fn=FakeRead())
    failing.search("x")
    assert failing.search("y")["searches_left"] == 2
    assert failing.steps[0].status == "error"
    assert failing.steps[0].detail == "No search provider was available."


def test_first_origin_of_a_url_is_kept(trail):
    trail.search("one")
    trail.search("two")  # returns the same URLs
    assert trail.lead_for("https://a.com/1").found_by == "search 1"
    assert trail.steps[1].new_leads == 0


# --- Reading ---


def test_only_leads_can_be_read(trail, read):
    out = trail.read("https://never-seen.example/")
    assert out["status"] == "error"
    assert "has not appeared" in out["message"]
    assert read.calls == []
    assert trail.steps == []  # refused without counting


def test_reading_a_lead_records_where_it_came_from(trail, read):
    trail.search("q")
    out = trail.read("https://a.com/1")
    assert out["status"] == "ok"
    assert out["reads_left"] == 2
    step = trail.steps[1]
    assert (step.kind, step.origin, step.status) == ("read", "search 1", "ok")
    assert step.source_ids == [source_id_for("https://a.com/1")]
    # read_page also gets the known URLs, as a second check.
    url, known = read.calls[0]
    assert url == "https://a.com/1" and "https://b.org/2" in known


def test_urls_are_matched_however_they_are_written(trail):
    trail.search("q")
    assert trail.read("https://www.a.com/1/")["status"] == "ok"


def test_page_links_become_leads_that_can_be_followed(trail, read):
    read.pages["https://a.com/1"] = {"leads": ["https://journal.example/case", "https://b.org/2"]}
    read.pages["https://journal.example/case"] = {"leads": ["https://archive.example/scan"]}
    trail.search("q")
    trail.read("https://a.com/1")
    trail.read("https://journal.example/case")
    trail.read("https://archive.example/scan")

    first_page = source_id_for("https://a.com/1")
    journal = source_id_for("https://journal.example/case")
    assert trail.lead_for("https://journal.example/case").found_by == f"page {first_page}"
    assert trail.lead_for("https://journal.example/case").label == "link to https://journal.example/case"
    assert trail.lead_for("https://b.org/2").found_by == "search 1"  # already known from search
    assert trail.steps[1].new_leads == 1
    assert [s.origin for s in trail.steps[1:]] == ["search 1", f"page {first_page}", f"page {journal}"]


def test_read_limit_is_enforced(trail, read):
    read.pages["https://a.com/1"] = {"leads": [f"https://c.org/{i}" for i in range(5)]}
    trail.search("q")
    trail.read("https://a.com/1")
    trail.read("https://c.org/0")
    trail.read("https://c.org/1")
    out = trail.read("https://c.org/2")
    assert out["status"] == "limit_reached"
    assert "limit of 3 page reads" in out["message"]
    assert len(read.calls) == MAX_READS


def test_the_same_page_is_not_read_twice(trail, read):
    trail.search("q")
    trail.read("https://a.com/1")
    out = trail.read("https://a.com/1/")
    assert "already tried in step 2" in out["message"]
    assert len(read.calls) == 1
    assert trail.read("https://b.org/2")["reads_left"] == 1  # the refusal did not count


def test_redirect_target_counts_as_read(trail, read):
    read.pages["https://a.com/1"] = {"final_url": "https://b.org/2"}
    trail.search("q")
    trail.read("https://a.com/1")
    assert "already tried in step 2" in trail.read("https://b.org/2")["message"]


def test_failed_reads_count_and_add_no_leads(trail, read):
    read.pages["https://a.com/1"] = {"status": "error", "message": "The site answered HTTP 404."}
    trail.search("q")
    out = trail.read("https://a.com/1")
    assert out["status"] == "error" and out["reads_left"] == 2
    assert trail.steps[1].detail == "The site answered HTTP 404."
    assert "already tried" in trail.read("https://a.com/1")["message"]  # not retried


# --- Parallel tool calls ---


def test_limits_hold_when_tools_run_at_the_same_time(read):
    started = threading.Barrier(10)

    def slow_search(query, site=""):
        time.sleep(0.01)
        return {"status": "ok", "results": [result(f"https://p.org/{query}")]}

    trail = ResearchTrail(search_fn=slow_search, read_fn=read)

    def go(i):
        started.wait()
        return trail.search(str(i))["status"]

    with ThreadPoolExecutor(max_workers=10) as pool:
        statuses = list(pool.map(go, range(10)))

    assert statuses.count("ok") == MAX_SEARCHES
    assert statuses.count("limit_reached") == 10 - MAX_SEARCHES
    assert sorted(s.number for s in trail.steps) == [1, 2, 3, 4]
    assert len(trail.leads) == MAX_SEARCHES


def test_parallel_reads_of_one_page_read_it_once(trail, read):
    trail.search("q")
    with ThreadPoolExecutor(max_workers=5) as pool:
        statuses = list(pool.map(lambda _: trail.read("https://a.com/1")["status"], range(5)))
    assert statuses.count("ok") == 1
    assert len(read.calls) == 1


# --- Reporting ---


def test_summary_shows_the_path(trail, read):
    read.pages["https://a.com/1"] = {"leads": ["https://journal.example/case"]}
    trail.search("lighthouses")
    trail.read("https://a.com/1")
    trail.read("https://unknown.example/")  # refused, not recorded
    trail.read("https://journal.example/case")
    sid = source_id_for("https://a.com/1")

    assert trail.summary() == [
        "1. search 'lighthouses': ok, 2 results",
        f"2. read https://a.com/1 (from search 1) [{sid}]: ok, 1,234 characters, 1 new leads",
        f"3. read https://journal.example/case (from page {sid}) "
        f"[{source_id_for('https://journal.example/case')}]: ok, 1,234 characters, 0 new leads",
    ]


# --- Tools ---


def test_tools_use_the_trail_and_wrap_for_langchain(trail, search):
    from langchain_core.tools import tool

    tools = make_tools(trail)
    assert [getattr(t, "name", None) or t.__name__ for t in tools] == [
        "record_plan", "search_web", "search_scholarly", "read_page", "record_discovery", "finish"]
    search_tool, read_tool = (tool(fn) for fn in (tools[1], tools[3]))  # the two research tools are plain functions
    assert (search_tool.name, read_tool.name) == ("search_web", "read_page")
    assert set(search_tool.args) == {"query", "site", "reason"}
    assert set(read_tool.args) == {"url", "reason"}

    search_tool.invoke({"query": "lighthouses"})
    assert read_tool.invoke({"url": "https://a.com/1"})["status"] == "ok"
    assert [s.kind for s in trail.steps] == ["search", "read"]


def test_each_run_gets_its_own_trail(search, read):
    first, second = ResearchTrail(search, read), ResearchTrail(search, read)
    first.search("q")
    assert second.steps == [] and second.leads == {}


# --- Blocked reads ---


BLOCKED = {"status": "blocked", "message": "The site's robots.txt asks automated tools not to read this page."}


def test_blocked_read_is_given_back(trail, read):
    read.pages["https://a.com/1"] = BLOCKED
    trail.search("q")
    out = trail.read("https://a.com/1")
    assert out["status"] == "blocked"
    assert out["reads_left"] == MAX_READS
    assert trail.reads_used == 0
    step = trail.steps[1]
    assert (step.status, step.counted, step.origin) == ("blocked", False, "search 1")


def test_attempted_failures_still_count(trail, read):
    read.pages["https://a.com/1"] = {"status": "error", "message": "The site answered HTTP 500."}
    trail.search("q")
    assert trail.read("https://a.com/1")["reads_left"] == MAX_READS - 1
    assert trail.steps[1].counted is True


def test_blocked_reads_do_not_use_up_the_limit(read):
    urls = [f"https://c.org/{i}" for i in range(8)]
    for u in urls[:5]:
        read.pages[u] = BLOCKED
    trail = ResearchTrail(search_fn=FakeSearch(urls), read_fn=read)
    trail.search("q")
    statuses = [trail.read(u)["status"] for u in urls]
    assert statuses == ["blocked"] * 5 + ["ok", "ok", "ok"]
    assert trail.reads_used == MAX_READS
    assert trail.read("https://b.org/never")["status"] == "error"  # unknown URL


def test_limit_is_reached_after_three_attempted_reads_with_blocks_between(read):
    urls = [f"https://c.org/{i}" for i in range(6)]
    read.pages[urls[1]] = BLOCKED
    read.pages[urls[3]] = BLOCKED
    trail = ResearchTrail(search_fn=FakeSearch(urls), read_fn=read)
    trail.search("q")
    statuses = [trail.read(u)["status"] for u in urls]
    assert statuses == ["ok", "blocked", "ok", "blocked", "ok", "limit_reached"]


def test_blocked_url_is_not_retried(trail, read):
    read.pages["https://a.com/1"] = BLOCKED
    trail.search("q")
    trail.read("https://a.com/1")
    assert "already tried in step 2" in trail.read("https://a.com/1")["message"]
    assert len(read.calls) == 1


def test_summary_marks_blocked_reads(trail, read):
    read.pages["https://a.com/1"] = BLOCKED
    trail.search("q")
    trail.read("https://a.com/1")
    assert trail.summary()[1] == (
        "2. read https://a.com/1 (from search 1): blocked (not counted), "
        "The site's robots.txt asks automated tools not to read this page."
    )


def test_parallel_reads_with_blocks_count_exactly(read):
    urls = [f"https://c.org/{i}" for i in range(12)]
    for i, u in enumerate(urls):
        read.pages[u] = {**BLOCKED, "delay": 0.02} if i % 2 else {"delay": 0.02}
    trail = ResearchTrail(search_fn=FakeSearch(urls), read_fn=read)
    trail.search("q")
    start = threading.Barrier(len(urls))

    def go(u):
        start.wait()
        return trail.read(u)["status"]

    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        statuses = list(pool.map(go, urls))

    # Never more than 3 attempted reads, and the count matches what was attempted.
    attempted = [s for s in trail.steps if s.kind == "read" and s.counted]
    assert statuses.count("ok") == len(attempted) == trail.reads_used
    # Zero successes is possible: if blocked reads hold every slot at the same moment,
    # the other reads are refused with "limit_reached" and never attempted.
    assert 0 <= trail.reads_used <= MAX_READS
    assert all(s.status == "blocked" for s in trail.steps if s.kind == "read" and not s.counted)
    assert len(read.calls) == statuses.count("ok") + statuses.count("blocked")


def test_reads_after_parallel_blocks_get_the_allowance_back(read):
    urls = [f"https://c.org/{i}" for i in range(6)]
    for u in urls[:3]:
        read.pages[u] = {**BLOCKED, "delay": 0.02}
    trail = ResearchTrail(search_fn=FakeSearch(urls), read_fn=read)
    trail.search("q")
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(lambda u: trail.read(u)["status"], urls[:3])) == ["blocked"] * 3
    assert trail.reads_used == 0
    assert [trail.read(u)["status"] for u in urls[3:]] == ["ok"] * 3


# --- Source text kept for evidence checks ---


def test_search_excerpts_are_kept_per_source(trail):
    trail.search("q1")
    trail.search("q2")  # the same results again add no duplicate excerpts
    source = trail.sources[source_id_for("https://a.com/1")]
    assert (source.url, source.title, source.excerpts, source.was_read) == ("https://a.com/1", "T", ["e"], False)


def test_read_page_text_is_kept(trail):
    trail.search("q")
    trail.read("https://a.com/1")
    source = trail.sources[source_id_for("https://a.com/1")]
    assert source.page_text == "x" * 1234 and source.was_read
    assert source.excerpts == ["e"]  # the search excerpt stays too


def test_page_text_is_kept_under_the_redirect_target_too(trail, read):
    read.pages["https://a.com/1"] = {"final_url": "https://c.net/3"}
    trail.search("q")
    trail.read("https://a.com/1")
    assert trail.sources[source_id_for("https://c.net/3")].page_text == "x" * 1234


def test_failed_and_blocked_reads_keep_no_page_text(trail, read):
    read.pages["https://a.com/1"] = {"status": "error", "message": "HTTP 404"}
    read.pages["https://b.org/2"] = {"status": "blocked", "message": "robots.txt"}
    trail.search("q")
    trail.read("https://a.com/1")
    trail.read("https://b.org/2")
    assert not any(source.was_read for source in trail.sources.values())


def test_limit_message_asks_the_model_to_finish(trail):
    for i in range(trail.max_searches):
        trail.search(f"q{i}")
    assert trail.search("more")["message"].endswith("record your discoveries, then call finish.")

# --- Budget: duplicate searches, reasons, unseen terms, source cap ---


def test_a_near_duplicate_search_is_refused_and_not_counted(search, read):
    trail = trail_module.ResearchTrail(search_fn=search, read_fn=read)
    assert trail.search("history of lighthouse keepers")["status"] == "ok"
    again = trail.search("lighthouse keepers history")
    assert again["status"] == "duplicate" and "search 1" in again["message"]
    assert trail.searches_used == 1 and len(search.calls) == 1
    step = trail.steps[-1]
    assert (step.status, step.counted) == ("duplicate", False)
    assert "(not counted)" in "\n".join(trail.summary())


def test_the_same_query_on_another_site_is_not_a_duplicate(search, read):
    trail = trail_module.ResearchTrail(search_fn=search, read_fn=read)
    trail.search("lighthouse keepers")
    assert trail.search("lighthouse keepers", site="gwern.net")["status"] == "ok"


def test_reasons_are_recorded_and_shown(search, read):
    trail = trail_module.ResearchTrail(search_fn=search, read_fn=read)
    trail.search("octopus", reason="Start with the plain topic")
    trail.read("https://a.com/1", reason="Look for the original source")
    assert [s.reason for s in trail.steps] == ["Start with the plain topic", "Look for the original source"]
    assert "[why: Look for the original source]" in "\n".join(trail.summary())


def test_long_reasons_are_trimmed(search, read):
    trail = trail_module.ResearchTrail(search_fn=search, read_fn=read)
    trail.search("octopus", reason="x" * 1000)
    assert len(trail.steps[0].reason) == trail_module.MAX_REASON_CHARS


def test_query_terms_that_no_result_showed_are_recorded(search, read):
    trail = trail_module.ResearchTrail(search_fn=search, read_fn=read)
    trail.task = "lighthouses"
    trail.search("lighthouses")
    assert trail.steps[0].unseen_terms == []  # the first query has nothing to be unseen against
    trail.search("Griffith lamp oil")
    assert trail.steps[1].unseen_terms == ["griffith"]
    assert "terms not seen in earlier results: griffith" in "\n".join(trail.summary())


def test_the_source_limit_trims_new_sources(read):
    from questbunny_harness.budget import Budget, Limits

    urls = [f"https://s{i}.org/p" for i in range(5)]
    budget = Budget(Limits(max_sources=3))
    trail = trail_module.ResearchTrail(search_fn=FakeSearch(urls), read_fn=read, budget=budget)
    out = trail.search("anything")
    assert len(out["results"]) == 3 and "limit of 3 sources" in out["sources_note"]
    assert len(trail.sources) == 3
