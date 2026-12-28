"""Runs the agent and prints each visible step, with timings and retries.

Only tool requests, tool results, the report and normal reply text are shown.
Reply text is always read through `.text`, which leaves out any private
reasoning blocks, so never print a message's raw `.content` for the model here.
"""

import json
import logging
import os
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from questbunny_harness.evidence import ReviewedReport, check_report
from questbunny_harness.schemas import ResearchReport
from questbunny_harness.trail import ResearchTrail

MAX_RESULT_CHARS = 2000
MAX_RETRY_REASON_CHARS = 300

# The Gemini library logs a message here just before it retries a request.
GEMINI_RETRY_LOGGER = "google_genai._api_client"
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
    """What a finished run produced. `report` is None if no report was handed in."""

    report: ResearchReport | None
    reviewed: ReviewedReport | None
    stats: RunStats

    @property
    def answered(self) -> bool:
        return self.report is not None


REPORT_TOOL = ResearchReport.__name__


def run_with_trace(
    agent: CompiledStateGraph,
    task: str,
    trail: ResearchTrail | None = None,
    stats: RunStats | None = None,
) -> RunResult:
    """Run the agent on a task, printing steps as they happen.

    If the agent hands in a report and a trail is given, the report's
    discoveries are checked against the trail's sources and printed. The trail
    and a summary of timings and retries are printed at the end, even when the
    run fails with an error.

    Args:
        stats: Filled in as the run goes, so the caller still has the timings
            if the run raises an error.
    """
    _print_step("TASK", task)
    report: ResearchReport | None = None
    reviewed: ReviewedReport | None = None
    stats = stats if stats is not None else RunStats()
    started = last_event = _clock()

    stream = agent.stream(
        {"messages": [{"role": "user", "content": task}]},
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
                    update = update or {}
                    handed_in = update.get("structured_response")
                    if step == "model" and isinstance(handed_in, ResearchReport):
                        report = handed_in
                    # Most middleware steps report no messages.
                    for message in update.get("messages") or []:
                        if step == "model" and isinstance(message, AIMessage):
                            _print_model_message(message, seconds)
                        elif step == "model" and isinstance(message, ToolMessage) and handed_in is None:
                            # The report did not fit the schema; the error goes back to the model.
                            _print_step("REPORT FORMAT ERROR", message.text)
                        elif step == "tools" and isinstance(message, ToolMessage):
                            _print_tool_result(message, seconds)
                        elif step.startswith("ModelCallLimitMiddleware"):
                            _print_step("STOPPED", message.text)
        if report is not None and trail is not None:
            reviewed = check_report(report, trail)
            print_discoveries(reviewed)
        elif report is not None:
            _print_step("REPORT", report.model_dump_json(indent=2))
    finally:
        stats.total_seconds = _clock() - started
        if trail is not None:
            _print_trail(trail)
        _print_summary(stats)

    return RunResult(report=report, reviewed=reviewed, stats=stats)


@contextmanager
def _show_gemini_retries(stats: RunStats) -> Iterator[None]:
    """Print a RETRY step whenever the Gemini library retries a request."""

    class RetryHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            stats.retries += 1
            _print_step("RETRY", _describe_retry(record.getMessage()))

    logger = logging.getLogger(GEMINI_RETRY_LOGGER)
    handler = RetryHandler(level=logging.INFO)
    previous_level = logger.level
    logger.addHandler(handler)
    if not logger.isEnabledFor(logging.INFO):
        logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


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
        if call["name"] == REPORT_TOOL:
            count = len(call["args"].get("discoveries") or [])
            _print_step(f"MODEL hands in {REPORT_TOOL} {took}".rstrip(), f"{count} discoveries")
        else:
            arguments = json.dumps(call["args"], ensure_ascii=False)
            _print_step(f"MODEL requests {call['name']} {took}".rstrip(), f"arguments: {arguments}")
        took = ""


def print_discoveries(reviewed: ReviewedReport) -> None:
    """Print the checked discoveries, then the rejected ones with reasons."""
    counts = (
        f"{len(reviewed.verified)} verified, {len(reviewed.excerpt_only)} excerpt only, "
        f"{len(reviewed.rejected)} rejected"
    )
    lines = [reviewed.summary or "(no summary)"]
    for number, item in enumerate(reviewed.accepted, 1):
        found = item.discovery
        label = "verified in a page that was read" if item.status == "verified" else "search excerpt only"
        lines += [
            "",
            f"{number}. {found.headline}",
            f"   evidence: {label}",
            f"   kind:     {found.kind}",
            f"   claim:    {found.claim}",
            f"   why:      {found.why_interesting}",
            f'   quote:    "{found.evidence_quote}"',
            f"   source:   {item.title or '(untitled)'} - {item.url} ({found.source_id})",
        ]
    if reviewed.rejected:
        lines += ["", "Rejected:"]
        lines += [f"- {item.discovery.headline} ({item.discovery.source_id}): {item.reason}" for item in reviewed.rejected]
    _print_step(f"DISCOVERIES ({counts})", "\n".join(lines))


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


def _print_summary(stats: RunStats) -> None:
    _print_step(
        "RUN SUMMARY",
        "\n".join(
            [
                f"total time:  {stats.total_seconds:.1f} s",
                f"model calls: {stats.model_calls} ({stats.model_seconds:.1f} s)",
                f"tool calls:  {stats.tool_calls} ({stats.tool_seconds:.1f} s)",
                f"retries:     {stats.retries}",
            ]
        ),
    )


def _took(seconds: float) -> str:
    return f"({seconds:.1f} s)"


def _print_step(heading: str, body: str) -> None:
    print(f"\n=== {heading} ===\n{body}", flush=True)
