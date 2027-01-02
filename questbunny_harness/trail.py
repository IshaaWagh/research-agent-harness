"""The research trail for one run: leads found, pages read and per-run limits.

A lead is any URL the run has seen: a search result or a link on a page that
was read. Only leads can be read, and each remembers where it was first found,
so every discovery can be traced back: search -> page -> linked page.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from questbunny_harness import page_reader, queries, scholarly_search, web_search
from questbunny_harness.budget import Budget, Limits
from questbunny_harness.discoveries import DiscoveryStore
from questbunny_harness.finish import FinishArgs, FinishState
from questbunny_harness.schemas import MAX_PLAN_REVISIONS, Discovery, Plan
from questbunny_harness.web_search import normalize_url, source_id_for

MAX_SEARCHES = Limits().max_searches  # the default limits live in budget.py
MAX_READS = Limits().max_reads
MAX_REASON_CHARS = 200
PAPERS = "(papers)"  # the search scope for scholarly search; cannot be a domain


@dataclass
class Lead:
    url: str
    source_id: str
    label: str  # search result title or link text
    found_by: str  # "search 1" or "page W1a2b3c"


@dataclass
class Step:
    number: int
    kind: str  # "search" or "read"
    target: str  # the query (with site) or the URL
    origin: str = ""  # for reads: where the URL was found
    status: str = "pending"  # ok, error, no_match, blocked (a read refused before any request) or duplicate
    counted: bool = True  # False when a blocked read was given back or a duplicate search refused
    detail: str = ""
    new_leads: int = 0
    source_ids: list[str] = field(default_factory=list)
    reason: str = ""  # why the model made this search or read, in its own words
    unseen_terms: list[str] = field(default_factory=list)  # specific query terms the run had never seen


@dataclass
class Source:
    """The text the model was shown for one source ID, kept for evidence checks."""

    source_id: str
    url: str
    title: str
    excerpts: list[str] = field(default_factory=list)  # from search results
    abstract: str = ""  # from scholarly search
    citation: str = ""  # for papers: authors, year and journal
    page_text: str = ""  # from a successful read_page

    @property
    def was_read(self) -> bool:
        return bool(self.page_text)


class ResearchTrail:
    """Tracks one run. Safe to use from tool calls that run at the same time."""

    def __init__(
        self,
        search_fn: Callable[..., dict[str, Any]] = web_search.search_web,
        read_fn: Callable[..., dict[str, Any]] = page_reader.read_page,
        max_searches: int | None = None,
        max_reads: int | None = None,
        budget: Budget | None = None,
        require_plan: bool = False,
        scholarly_fn: Callable[[str], dict[str, Any]] = scholarly_search.search_scholarly,
    ):
        self._search_fn = search_fn
        self._read_fn = read_fn
        self._scholarly_fn = scholarly_fn
        self.budget = budget or Budget()
        self.max_searches = max_searches if max_searches is not None else self.budget.limits.max_searches
        self.max_reads = max_reads if max_reads is not None else self.budget.limits.max_reads
        self.leads: dict[str, Lead] = {}  # normalized URL -> lead
        self.steps: list[Step] = []
        self.sources: dict[str, Source] = {}  # source ID -> text the model saw
        self.plan: Plan | None = None  # recorded by the model through record_plan
        self.plan_revisions = 0
        self.require_plan = require_plan  # if set, searching and reading wait for a plan
        self.briefing = ""  # for a resumed run: the task plus what was found before
        self.resumed_from = ""  # the run file it continues
        self.task = ""  # what the user asked; set when the run starts
        # Application-owned state that the model's proposals go through.
        self.discoveries = DiscoveryStore(self.sources)
        self.finish_state = FinishState(self)
        self._read_urls: dict[str, int] = {}  # normalized URL -> step number
        self._searches = 0
        self._reads = 0
        self._queries: list[tuple[int, str, str]] = []  # (step number, query, site) of searches run
        self._lock = threading.Lock()

    # --- Searching ---

    def record_plan(self, plan: Plan) -> dict[str, Any]:
        """Store the model's plan. It may be revised a couple of times as the research teaches it more."""
        with self._lock:
            if self.plan is not None:
                if self.plan_revisions >= MAX_PLAN_REVISIONS:
                    return {"status": "limit_reached", "message": "The plan has been revised as often as allowed. Continue with it."}
                self.plan_revisions += 1
            self.plan = plan
            return {
                "status": "recorded",
                "revisions_left": MAX_PLAN_REVISIONS - self.plan_revisions,
                "message": "Plan recorded. Start with a plain search for the topic.",
            }

    def _needs_plan(self) -> dict[str, Any] | None:
        if self.require_plan and self.plan is None:
            return {
                "status": "plan_required",
                "message": "Nothing was run or counted. Call record_plan first: say what you understand the "
                "curiosity to be, its tags, the angles and the kinds of discoveries you will look for.",
            }
        return None

    def search(self, query: str, site: str = "", reason: str = "") -> dict[str, Any]:
        """Search the web, or one website."""
        label = f"{query!r}" + (f" on {site}" if site else "")
        return self._run_search(
            query, site, label, reason, lambda: self._search_fn(query, site=site) if site else self._search_fn(query)
        )

    def search_scholarly(self, query: str, reason: str = "") -> dict[str, Any]:
        """Search paper abstracts. Shares the search limit with web searches."""
        return self._run_search(query, PAPERS, f"{query!r} in papers", reason, lambda: self._scholarly_fn(query))

    def _run_search(
        self, query: str, scope: str, label: str, reason: str, run: Callable[[], dict[str, Any]]
    ) -> dict[str, Any]:
        """One counted search. `scope` is where it looks, so the same query elsewhere is not a duplicate."""
        if (needs := self._needs_plan()) is not None:
            return needs
        reason = reason.strip()[:MAX_REASON_CHARS]
        with self._lock:
            if self._searches >= self.max_searches:
                return _limit("search", self.max_searches)
            earlier = next((n for n, q, s in self._queries if s == scope and queries.similar(q, query)), None)
            if earlier is not None:
                # Refused before it costs anything: the same question was already asked.
                step = self._new_step("search", label, reason=reason)
                step.status, step.counted = "duplicate", False
                step.detail = f"too similar to search {earlier}"
                return {
                    "status": "duplicate",
                    "message": f"This search is too similar to search {earlier} and was not run or counted. "
                    "Look from a different angle, search somewhere else, or read a page.",
                    "searches_left": self.max_searches - self._searches,
                }
            self._searches += 1  # counted before searching: failed searches may still use credits
            step = self._new_step("search", label, reason=reason)
            self._queries.append((step.number, query, scope))
            if len(self._queries) > 1:  # the first query can only draw on the task itself
                step.unseen_terms = queries.unseen_terms(query, self._seen_texts())

        result = run()

        with self._lock:
            found = self._within_source_limit(result.get("results", []))
            if len(found) < len(result.get("results", [])):
                result = {
                    **result,
                    "results": found,
                    "sources_note": f"The limit of {self.budget.limits.max_sources} sources was reached; "
                    "the remaining results were left out.",
                }
            step.status = result.get("status", "error")
            step.detail = result.get("message", "") or f"{len(found)} results"
            step.source_ids = [item["source_id"] for item in found]
            for item in found:
                source = self._source(item["source_id"], item["url"], item.get("title", ""))
                excerpt = item.get("excerpt", "")
                if excerpt and excerpt not in source.excerpts:
                    source.excerpts.append(excerpt)
                source.abstract = source.abstract or item.get("abstract", "")
                source.citation = source.citation or item.get("citation", "")
            origin = f"search {step.number}"
            step.new_leads = sum(self._add_lead(item["url"], item["title"], origin) for item in found)
            # Papers may have a second, openly readable address.
            step.new_leads += sum(
                self._add_lead(item["open_access_url"], item["title"], origin)
                for item in found
                if item.get("open_access_url")
            )
            return {**result, "searches_left": self.max_searches - self._searches}

    # --- Reading ---

    def read(self, url: str, reason: str = "") -> dict[str, Any]:
        if (needs := self._needs_plan()) is not None:
            return needs
        url = url.strip()
        reason = reason.strip()[:MAX_REASON_CHARS]
        key = normalize_url(url)
        with self._lock:
            lead = self.leads.get(key)
            if lead is None:
                return _refused(url, "This URL has not appeared in search results or on a page read earlier.")
            if key in self._read_urls:
                return _refused(url, f"This page was already tried in step {self._read_urls[key]}.")
            if self._reads >= self.max_reads:
                return _limit("read", self.max_reads)
            self._reads += 1
            step = self._new_step("read", url, origin=lead.found_by, reason=reason)
            self._read_urls[key] = step.number
            known = {lead.url for lead in self.leads.values()}

        result = self._read_fn(url, known_urls=known)

        with self._lock:
            step.status = result.get("status", "error")
            if step.status == "blocked":
                # Nothing was requested from the site, so the read is given back.
                # Done under the same lock that took it, so parallel reads stay exact.
                self._reads -= 1
                step.counted = False
                step.detail = result.get("message", "")
            elif step.status == "ok":
                step.source_ids = [result["source_id"]]
                # Kept under the requested URL's ID, and the final URL's after a redirect.
                final_url = result.get("final_url") or url
                for source_id, source_url in {result["source_id"]: url, source_id_for(final_url): final_url}.items():
                    source = self._source(source_id, source_url, result.get("title", ""))
                    source.page_text = result.get("text", "")
                # A redirect target counts as read too, so it isn't read twice.
                self._read_urls.setdefault(normalize_url(result.get("final_url") or url), step.number)
                origin = f"page {result['source_id']}"
                step.new_leads = sum(self._add_lead(item["url"], item["text"], origin) for item in result["leads"])
                step.detail = f"{len(result['text']):,} characters, {step.new_leads} new leads"
            else:
                step.detail = result.get("message", "")
            return {**result, "reads_left": self.max_reads - self._reads}

    # --- Reporting ---

    def summary(self) -> list[str]:
        """One line per step, for the trace."""
        lines = []
        for step in self.steps:
            origin = f" (from {step.origin})" if step.origin else ""
            ids = f" [{', '.join(step.source_ids)}]" if step.kind == "read" and step.source_ids else ""
            status = f"{step.status} (not counted)" if not step.counted else step.status
            why = f" [why: {step.reason}]" if step.reason else ""
            unseen = (
                f" [terms not seen in earlier results: {', '.join(step.unseen_terms)}]" if step.unseen_terms else ""
            )
            lines.append(f"{step.number}. {step.kind} {step.target}{origin}{ids}{why}: {status}, {step.detail}{unseen}")
        return lines

    @property
    def reads_used(self) -> int:
        return self._reads

    @property
    def searches_used(self) -> int:
        return self._searches

    def lead_for(self, url: str) -> Lead | None:
        return self.leads.get(normalize_url(url))

    # --- Helpers (call with the lock held) ---

    def _seen_texts(self) -> list[str]:
        """Everything the run has seen, to tell whether a query term came from evidence."""
        texts = [self.task]
        for source in self.sources.values():
            texts += [source.title, source.page_text, source.abstract, source.citation, *source.excerpts]
        texts += [lead.label for lead in self.leads.values()]
        return texts

    def _within_source_limit(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep results from sources already known, and new ones only up to the source limit."""
        room = self.budget.limits.max_sources - len(self.sources)
        kept = []
        for item in results:
            if item["source_id"] in self.sources:
                kept.append(item)
            elif room > 0:
                kept.append(item)
                room -= 1
        return kept

    def _new_step(self, kind: str, target: str, origin: str = "", reason: str = "") -> Step:
        step = Step(number=len(self.steps) + 1, kind=kind, target=target, origin=origin, reason=reason)
        self.steps.append(step)
        return step

    def _source(self, source_id: str, url: str, title: str) -> Source:
        source = self.sources.get(source_id)
        if source is None:
            source = self.sources[source_id] = Source(source_id=source_id, url=url, title=title)
        elif title and not source.title:
            source.title = title
        return source

    def _add_lead(self, url: str, label: str, found_by: str) -> bool:
        key = normalize_url(url)
        if not url or key in self.leads:
            return False  # the first place a URL was found is kept
        self.leads[key] = Lead(url=url, source_id=source_id_for(url), label=label, found_by=found_by)
        return True


def make_tools(trail: ResearchTrail) -> list[Callable[..., dict[str, Any]] | BaseTool]:
    """The tools for one run: three for research, three that hand the model's proposals
    to the application (record_plan, record_discovery and finish)."""

    def search_web(query: str, site: str = "", reason: str = "") -> dict[str, Any]:
        """Search the web for pages about a topic, including small independent sites.

        Leave `site` empty to search widely. Set `site` to a domain from earlier
        results, such as "example.org", to search only that website for more on
        a lead. Each run allows only a few searches; the result says how many
        are left.

        Args:
            query: What to look for, in a few specific words.
            site: Optional domain to search within.
            reason: Optional, a few words on which result or lead this follows.
        """
        return trail.search(query, site, reason)

    def read_page(url: str, reason: str = "") -> dict[str, Any]:
        """Read a page found by search_web, or linked from a page read earlier.

        Returns the page's main text and its links, which can be read next to
        follow a lead deeper. Each run allows only a few reads; the result says
        how many are left.

        Args:
            url: The page's URL, exactly as it appeared in a result or link.
            reason: Optional, a few words on why this page is worth reading.
        """
        return trail.read(url, reason)

    def search_scholarly(query: str, reason: str = "") -> dict[str, Any]:
        """Search scholarly papers and return their abstracts.

        Use it when research, studies or historical scholarship could hold a
        surprising finding or test a popular story. Use two to four specific
        words. An abstract is only the authors' summary of what they found. It
        counts towards the same search limit as search_web.

        Args:
            query: What to look for, in two to four specific words.
            reason: Optional, a few words on which result or lead this follows.
        """
        return trail.search_scholarly(query, reason)

    def record_discovery(
        headline: str,
        claim: str,
        why_interesting: str,
        kind: str,
        source_id: str,
        evidence_quote: str,
        caveat: str = "",
    ) -> dict[str, Any]:
        return trail.discoveries.propose(
            Discovery(
                headline=headline,
                claim=claim,
                why_interesting=why_interesting,
                kind=kind,  # type: ignore[arg-type]  # checked by the schema
                source_id=source_id,
                evidence_quote=evidence_quote,
                caveat=caveat,
            )
        )

    def record_plan(**fields: Any) -> dict[str, Any]:
        return trail.record_plan(Plan(**fields))

    def finish(**fields: Any) -> dict[str, Any]:
        return trail.finish_state.submit(FinishArgs(**fields))

    return [
        StructuredTool.from_function(
            func=record_plan,
            name="record_plan",
            description=(
                "Record your plan before researching: what the curiosity is really about, tags, the "
                "angles to investigate and the kinds of discoveries to look for. You may revise it "
                "twice as you learn more. Searching waits until a plan is recorded."
            ),
            args_schema=Plan,
        ),
        search_web,
        search_scholarly,
        read_page,
        StructuredTool.from_function(
            func=record_discovery,
            name="record_discovery",
            description=(
                "Record one discovery. The application checks at once that evidence_quote appears in the "
                "text returned for source_id, and replies with the discovery's ID (D1, D2, ...) and whether "
                "it is verified (found in a page you read), abstract_only (found in a paper's abstract), "
                "excerpt_only (found only in a search excerpt), "
                "or rejected with the reason. Record a discovery as soon as you find it."
            ),
            args_schema=Discovery,
        ),
        StructuredTool.from_function(
            func=finish,
            name="finish",
            description=(
                "Finish the run. Provide an outline that arranges recorded discoveries (by ID) into a "
                "narrative, with 2 to 4 directions for what to explore next, or set insufficient_evidence_reason if the evidence cannot support one. The "
                "application validates the outline and may return errors for you to correct. It then asks you to "
                "check your claims against their sources: call finish again with claim_checks."
            ),
            args_schema=FinishArgs,
        ),
    ]


def _limit(kind: str, limit: int) -> dict[str, Any]:
    plural = "searches" if kind == "search" else "page reads"
    return {
        "status": "limit_reached",
        "message": f"This run's limit of {limit} {plural} has been reached. Work with what has been found so far, record your discoveries, then call finish.",
    }


def _refused(url: str, message: str) -> dict[str, Any]:
    return {"status": "error", "url": url, "message": message}
