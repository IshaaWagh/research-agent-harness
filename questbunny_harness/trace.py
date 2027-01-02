"""Runs the agent and prints each visible step, with timings and retries.

Only tool requests, tool results, the final result and normal reply text are
shown. Reply text is always read through `.text`, which leaves out any private
reasoning blocks, so never print a message's raw `.content` for the model here.

The result is never read from the model's reply. The application builds it from
its own state (`trail.finish_state`), so a run that is cut short still has the
best valid partial result.
"""

import json
import logging
import os
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from questbunny_harness.evidence import RejectedDiscovery
from questbunny_harness.schemas import ResearchResult
from questbunny_harness.trail import ResearchTrail

MAX_RESULT_CHARS = 2000
EVIDENCE_LABELS = {
    "verified": "verified in a page that was read",
    "abstract_only": "paper abstract only",
    "excerpt_only": "search excerpt only",
}
CLAIM_CHECK_LABELS = {
    "unchecked": "not compared with the source",
    "kept": "compared with the source by the model, kept",
    "corrected": "compared with the source by the model, corrected",
    "flagged": "the model noted a problem but did not correct it",
}
MAX_RETRY_REASON_CHARS = 300

# The Gemini library logs a message here just before it retries a request.
GEMINI_RETRY_LOGGER = "google_genai._api_client"
HARNESS_RETRY_LOGGER = "questbunny_harness.agent"  # the same, for the waits on a busy Gemini (503)
_RETRY_MESSAGE = re.compile(r"Retrying .+? in (?P<wait>[\d.]+) seconds as it raised (?P<reason>.+)", re.S)

# A function so tests can replace the clock.
_clock = time.monotonic


@dataclass
class RunStats:
    """Totals for one run, printed in the summary."""

    model_calls: int = 0
    model_seconds: float = 0.0
    tool_calls: int = 0
    tool_seconds: float = 0.0
    retries: int = 0
    total_seconds: float = 0.0


@dataclass
class RunResult:
    """What a run produced. `result` is None only when no trail was given."""

    result: ResearchResult | None
    stats: RunStats

    @property
    def answered(self) -> bool:
        """True when the model finished with a validated outline."""
        return self.result is not None and self.result.status == "complete"


def run_with_trace(
    agent: CompiledStateGraph,
    task: str,
    trail: ResearchTrail | None = None,
    stats: RunStats | None = None,
) -> RunResult:
    """Run the agent on a task, printing steps as they happen.

    At the end, even when the run fails with an error, the result (or the best
    valid partial result), the research trail and a summary of timings and
    retries are printed.

    Args:
        stats: Filled in as the run goes, so the caller still has the timings
            if the run raises an error.
    """
    _print_step("TASK", task)
    if trail is not None and trail.resumed_from:
        _print_step(
            "RESUMED",
            f"continuing {trail.resumed_from}: {len(trail.discoveries.accepted)} discoveries kept, "
            f"{trail.searches_used} searches and {trail.reads_used} page reads already used",
        )
    stats = stats if stats is not None else RunStats()
    if trail is not None:
        trail.task = task
    started = last_event = _clock()

    stream = agent.stream(
        {"messages": [{"role": "user", "content": (trail.briefing if trail else "") or task}]},
        stream_mode="updates",  # one event after each step of the loop
        version="v2",
    )
    try:
        with _show_gemini_retries(stats):
            for event in stream:
                # Each event arrives as its step finishes, so the time since the
                # previous event is how long this step took.
                now = _clock()
                seconds, last_event = now - last_event, now
                for step, update in event["data"].items():
                    if step == "model":
                        stats.model_calls += 1
                        stats.model_seconds += seconds
                    elif step == "tools":
                        stats.tool_calls += 1
                        stats.tool_seconds += seconds
                    # Most middleware steps report no messages.
                    for message in (update or {}).get("messages") or []:
                        if step == "model" and isinstance(message, AIMessage):
                            _print_model_message(message, seconds)
                        elif step == "tools" and isinstance(message, ToolMessage):
                            _print_tool_result(message, seconds)
                        elif step.startswith("ModelCallLimitMiddleware") or message.additional_kwargs.get("budget_stop"):
                            _print_step("STOPPED", message.text)
    finally:
        stats.total_seconds = _clock() - started
        result = None
        if trail is not None:
            result = trail.finish_state.result
            if result is None:
                interrupted = sys.exc_info()[1] is not None
                limit = trail.budget.exhausted_reason()
                if interrupted:
                    why = "The run was interrupted by an error before the model called finish."
                elif limit:
                    why = f"The run ended before the model called finish: the {limit} was reached."
                else:
                    why = "The run ended before the model called finish (a reply had no tool call)."
                result = trail.finish_state.partial(why)
            print_result(result, trail.discoveries.rejected)
            _print_trail(trail)
        _print_summary(stats, trail)

    return RunResult(result=result, stats=stats)


@contextmanager
def _show_gemini_retries(stats: RunStats) -> Iterator[None]:
    """Print a RETRY step whenever the Gemini library or the harness retries a request."""

    class RetryHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            message = record.getMessage()
            retrying = not message.startswith("Not retrying")
            stats.retries += retrying
            _print_step("RETRY" if retrying else "NO RETRY", _describe_retry(message))

    handler = RetryHandler(level=logging.INFO)
    loggers = [logging.getLogger(name) for name in (GEMINI_RETRY_LOGGER, HARNESS_RETRY_LOGGER)]
    previous_levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.addHandler(handler)
        if not logger.isEnabledFor(logging.INFO):
            logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        for logger, level in zip(loggers, previous_levels):
            logger.removeHandler(handler)
            logger.setLevel(level)


def _describe_retry(message: str) -> str:
    """Turn the library's retry log line into a short, key-free sentence."""
    match = _RETRY_MESSAGE.search(message)
    if match:
        reason = match["reason"].strip().rstrip(".")
        text = f"Gemini request failed ({reason}). Trying again in {match['wait']} seconds."
    else:
        text = message
    key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if key:
        text = text.replace(key, "[REDACTED]")
    if len(text) > MAX_RETRY_REASON_CHARS:
        text = text[:MAX_RETRY_REASON_CHARS] + "..."
    return text


def _print_model_message(message: AIMessage, seconds: float) -> None:
    took = _took(seconds)
    if not message.tool_calls:
        # Only expected if a model ignores the instruction to always call a tool.
        _print_step(f"MODEL {took}", message.text or "(the model returned no text)")
        return

    if message.text:
        _print_step(f"MODEL {took}", message.text)
        took = ""  # Show the time once, on the first heading of this reply.
    for call in message.tool_calls:
        arguments = json.dumps(call["args"], ensure_ascii=False)
        _print_step(f"MODEL requests {call['name']} {took}".rstrip(), f"arguments: {arguments}")
        took = ""


def print_result(result: ResearchResult, rejected: list[RejectedDiscovery] | None = None) -> None:
    """Print the result: outline, discoveries with their evidence, limitations and errors."""
    rejected = rejected or []
    verified = sum(d.evidence_status == "verified" for d in result.discoveries)
    abstracts = sum(d.evidence_status == "abstract_only" for d in result.discoveries)
    counts = (
        f"{verified} verified, "
        + (f"{abstracts} abstract only, " if abstracts else "")
        + f"{len(result.discoveries) - verified - abstracts} excerpt only, {len(rejected)} rejected"
    )
    lines: list[str] = []
    plan = result.plan
    if plan is not None:
        lines += [
            f"plan:    {plan.understanding}",
            f"tags:    {', '.join(plan.tags)}",
            f"intent:  {plan.search_intent}",
            f"angles:  {'; '.join(plan.angles)}",
            f"seeking: {', '.join(plan.seeking)} (from {', '.join(plan.source_types)})",
            "",
        ]
    outline = result.outline
    if outline is not None:
        lines += [f"subject: {outline.subject}", f"angle:   {outline.angle}", f"opening: {outline.opening_section_id}", ""]
        for number, section in enumerate(outline.sections, 1):
            after = f", after {', '.join(section.depends_on)}" if section.depends_on else ""
            lines += [
                f"{number}. [{section.id}] {section.structure}: {section.purpose}",
                f"   uses {', '.join(section.discovery_ids) or '(nothing)'}{after}",
            ]
        lines.append("")
    sources = {source.id: source for source in result.sources}
    for item in result.discoveries:
        label = EVIDENCE_LABELS[item.evidence_status]
        source = sources.get(item.source_id)
        lines += [
            f"{item.id}. {item.headline}",
            f"   evidence: {label}",
            f"   kind:     {item.kind}",
            f"   claim:    {item.claim}",
            f"   why:      {item.why_interesting}",
            f"   wording:  {CLAIM_CHECK_LABELS[item.claim_check]}",
            f'   quote:    "{item.evidence_quote}"',
            f"   source:   {(source.title if source else '') or '(untitled)'} - {source.url if source else '?'} ({item.source_id})",
        ]
        if source and source.citation:
            lines.append(f"   paper:    {source.citation}")
        if item.caveat:
            lines.append(f"   caveat:   {item.caveat}")
    if not result.discoveries:
        lines.append("(no discoveries recorded)")
    if outline is not None:
        lines += ["", f"takeaway: {outline.conclusion.takeaway}"]
        lines += [f"uncertain: {text}" for text in outline.conclusion.uncertainties]
        lines += [f"could enrich {lead.section_id}: {lead.lead} ({lead.why})" for lead in outline.enrichment_leads]
    if result.directions:
        lines += ["", "Where next (suggestions, not researched yet):"]
        for direction in result.directions:
            cue = f" [{direction.action_cue}]" if direction.action_cue else ""
            lines += [f"{direction.id}. {direction.destination}{cue}", f"   from {direction.from_discovery_id}: {direction.connection}"]
            if direction.lead_url:
                lines.append(f"   start at: {direction.lead_title or '(untitled)'} - {direction.lead_url}")
        lines.append("")
    if result.unused_discovery_ids and outline is not None:
        lines.append(f"not used in the outline: {', '.join(result.unused_discovery_ids)}")
    if result.limitations:
        lines += ["", "Limitations:", *[f"- {text}" for text in result.limitations]]
    if result.validation_errors:
        lines += ["", "Validation errors:", *[f"- {text}" for text in result.validation_errors]]
    if rejected:
        lines += ["", "Rejected proposals:"]
        lines += [f"- {item.discovery.headline} ({item.discovery.source_id}): {item.reason}" for item in rejected]
    _print_step(f"RESULT: {result.status.upper()} ({counts})", "\n".join(lines))


def _print_tool_result(message: ToolMessage, seconds: float) -> None:
    label = "TOOL ERROR" if message.status == "error" else "TOOL RESULT"
    text = message.text
    try:
        text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        pass  # Plain text, such as an error message.
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + "\n... (shortened here; the model received all of it)"
    _print_step(f"{label} from {message.name} {_took(seconds)}", text)


def _print_trail(trail: ResearchTrail) -> None:
    lines = trail.summary() or ["(no searches or page reads)"]
    lines.append(
        f"searches used: {trail.searches_used} of {trail.max_searches}, "
        f"page reads used: {trail.reads_used} of {trail.max_reads}, leads known: {len(trail.leads)}"
    )
    _print_step("RESEARCH TRAIL", "\n".join(lines))


def _print_summary(stats: RunStats, trail: ResearchTrail | None = None) -> None:
    budget_lines = _budget_lines(trail) if trail is not None else []
    _print_step(
        "RUN SUMMARY",
        "\n".join(
            [
                f"total time:  {stats.total_seconds:.1f} s",
                f"model calls: {stats.model_calls} ({stats.model_seconds:.1f} s)",
                f"tool calls:  {stats.tool_calls} ({stats.tool_seconds:.1f} s)",
                f"retries:     {stats.retries}",
                *budget_lines,
            ]
        ),
    )


def _budget_lines(trail: ResearchTrail) -> list[str]:
    snap, limits = trail.budget.snapshot(), trail.budget.limits
    lines = [
        f"budget:      {snap['model_calls']} of {limits.max_model_calls} model calls, "
        f"{snap['seconds']:.0f} of {limits.max_seconds:.0f} s"
    ]
    if snap["input_tokens"] is not None:
        lines.append(f"tokens:      {snap['input_tokens']} in, {snap['output_tokens']} out")
    if snap["wrap_up"]:
        lines.append(f"wrap-up:     {snap['wrap_up']}")
    if snap["stopped"]:
        lines.append(f"stopped:     {snap['stopped']}")
    return lines


def _took(seconds: float) -> str:
    return f"({seconds:.1f} s)"


def _print_step(heading: str, body: str) -> None:
    print(f"\n=== {heading} ===\n{body}", flush=True)
