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

from questbunny_harness import page_reader, web_search
from questbunny_harness.discoveries import DiscoveryStore
from questbunny_harness.finish import FinishArgs, FinishState
from questbunny_harness.schemas import Discovery
from questbunny_harness.web_search import normalize_url, source_id_for

MAX_SEARCHES = 4  # a wide search with seeds costs 2 Tavily credits, so at most 8 a run
MAX_READS = 3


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
    status: str = "pending"  # ok, error, no_match, or blocked (a read refused before any request)
    counted: bool = True  # False when a blocked read was given back
    detail: str = ""
    new_leads: int = 0
    source_ids: list[str] = field(default_factory=list)


@dataclass
class Source:
    """The text the model was shown for one source ID, kept for evidence checks."""

    source_id: str
    url: str
    title: str
    excerpts: list[str] = field(default_factory=list)  # from search results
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
        max_searches: int = MAX_SEARCHES,
        max_reads: int = MAX_READS,
    ):
        self._search_fn = search_fn
        self._read_fn = read_fn
        self.max_searches = max_searches
        self.max_reads = max_reads
        self.leads: dict[str, Lead] = {}  # normalized URL -> lead
        self.steps: list[Step] = []
        self.sources: dict[str, Source] = {}  # source ID -> text the model saw
        self.task = ""  # what the user asked; set when the run starts
        # Application-owned state that the model's proposals go through.
        self.discoveries = DiscoveryStore(self.sources)
        self.finish_state = FinishState(self)
        self._read_urls: dict[str, int] = {}  # normalized URL -> step number
        self._searches = 0
        self._reads = 0
        self._lock = threading.Lock()

    # --- Searching ---

    def search(self, query: str, site: str = "") -> dict[str, Any]:
        with self._lock:
            if self._searches >= self.max_searches:
                return _limit("search", self.max_searches)
            self._searches += 1  # counted before searching: failed searches may still use credits
            step = self._new_step("search", f"{query!r}" + (f" on {site}" if site else ""))

        result = self._search_fn(query, site=site) if site else self._search_fn(query)

        with self._lock:
            found = result.get("results", [])
            step.status = result.get("status", "error")
            step.detail = result.get("message", "") or f"{len(found)} results"
            step.source_ids = [item["source_id"] for item in found]
            for item in found:
                source = self._source(item["source_id"], item["url"], item.get("title", ""))
                excerpt = item.get("excerpt", "")
                if excerpt and excerpt not in source.excerpts:
                    source.excerpts.append(excerpt)
            step.new_leads = sum(
                self._add_lead(item["url"], item["title"], f"search {step.number}") for item in found
            )
            return {**result, "searches_left": self.max_searches - self._searches}

    # --- Reading ---

    def read(self, url: str) -> dict[str, Any]:
        url = url.strip()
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
            step = self._new_step("read", url, origin=lead.found_by)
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
            status = "blocked (not counted)" if not step.counted else step.status
            lines.append(f"{step.number}. {step.kind} {step.target}{origin}{ids}: {status}, {step.detail}")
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

    def _new_step(self, kind: str, target: str, origin: str = "") -> Step:
        step = Step(number=len(self.steps) + 1, kind=kind, target=target, origin=origin)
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
    """The tools for one run: two for research, two that hand the model's proposals
    to the application (record_discovery and finish)."""

    def search_web(query: str, site: str = "") -> dict[str, Any]:
        """Search the web for pages about a topic, including small independent sites.

        Leave `site` empty to search widely. Set `site` to a domain from earlier
        results, such as "example.org", to search only that website for more on
        a lead. Each run allows only a few searches; the result says how many
        are left.

        Args:
            query: What to look for, in a few specific words.
            site: Optional domain to search within.
        """
        return trail.search(query, site)

    def read_page(url: str) -> dict[str, Any]:
        """Read a page found by search_web, or linked from a page read earlier.

        Returns the page's main text and its links, which can be read next to
        follow a lead deeper. Each run allows only a few reads; the result says
        how many are left.

        Args:
            url: The page's URL, exactly as it appeared in a result or link.
        """
        return trail.read(url)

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

    def finish(**fields: Any) -> dict[str, Any]:
        return trail.finish_state.submit(FinishArgs(**fields))

    return [
        search_web,
        read_page,
        StructuredTool.from_function(
            func=record_discovery,
            name="record_discovery",
            description=(
                "Record one discovery. The application checks at once that evidence_quote appears in the "
                "text returned for source_id, and replies with the discovery's ID (D1, D2, ...) and whether "
                "it is verified (found in a page you read), excerpt_only (found only in a search excerpt), "
                "or rejected with the reason. Record a discovery as soon as you find it."
            ),
            args_schema=Discovery,
        ),
        StructuredTool.from_function(
            func=finish,
            name="finish",
            description=(
                "Finish the run. Provide an outline that arranges recorded discoveries (by ID) into a "
                "narrative, or set insufficient_evidence_reason if the evidence cannot support one. The "
                "application validates the outline and may return errors for you to correct."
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
