"""Command line entry point: python -m questbunny_harness "your query"."""

import argparse
import os
import sys
from dataclasses import asdict

import httpx2  # Installed by the Gemini library, which lets its network errors through.
from langchain_core.exceptions import ModelError, ModelRateLimitError, ModelTimeoutError

from questbunny_harness.agent import MODEL_MAX_ATTEMPTS, MODEL_TIMEOUT_SECONDS, build_agent
from questbunny_harness.config import ConfigError, load_settings
from questbunny_harness.resume import LATEST, ResumeError, load_run, restore
from questbunny_harness.runs import save_run
from questbunny_harness.schemas import ResearchResult
from questbunny_harness.trace import RunStats, run_with_trace
from questbunny_harness.budget import Budget
from questbunny_harness.rate_limits import rate_limit
from questbunny_harness.trail import ResearchTrail


def main(argv: list[str] | None = None) -> int:
    """Run one research query and return the process exit code.

    0 = the model finished with a validated outline, 1 = the run failed or its result is
    degraded, partial or insufficient_evidence, 2 = bad input or settings. Every run
    that starts is saved to the runs folder, with its best valid result.
    """
    parser = argparse.ArgumentParser(
        prog="python -m questbunny_harness",
        description="Run the QuestBunny research agent on one query and show each step.",
    )
    parser.add_argument("query", nargs="?", help="what to research, in quotes")
    parser.add_argument(
        "--resume",
        nargs="?",
        const=LATEST,
        metavar="RUN_FILE",
        help="continue a run that stopped early: a file from the runs folder, or nothing for the latest one",
    )
    arguments = parser.parse_args(argv)
    query = (arguments.query or "").strip()
    if arguments.resume and query:
        parser.error("give a query or --resume, not both")
    if not arguments.resume and not query:
        parser.error("the query is empty")

    # Some Windows terminals cannot show every character; avoid crashing on them.
    sys.stdout.reconfigure(errors="replace")

    try:
        settings = load_settings()
    except ConfigError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2

    if not os.environ.get("TAVILY_API_KEY", "").strip():
        print(
            "Warning: TAVILY_API_KEY is not set, so only Marginalia will be searched. "
            "Add it to .env for general web search.",
            file=sys.stderr,
        )

    trail = ResearchTrail(budget=Budget(settings.limits), require_plan=True)  # one per run: its leads and limits belong to this query only
    if arguments.resume:
        try:
            path, record = load_run(arguments.resume)
            restore(record, trail)
        except ResumeError as error:
            print(f"Cannot resume: {error}", file=sys.stderr)
            return 2
        trail.resumed_from = path.name
        query = trail.task
    stats = RunStats()
    run = None
    try:
        run = run_with_trace(build_agent(settings.model, trail), query, trail, stats)
        outcome = run.result.status if run.result else "partial"
        if not run.answered:
            print(f"\nThe run did not produce a complete result (status: {outcome}).", file=sys.stderr)
    except (httpx2.TimeoutException, ModelTimeoutError):
        outcome = "error: Gemini timed out"
        print(
            f"\nTimeout: Gemini did not respond after {MODEL_MAX_ATTEMPTS} attempts of up to "
            f"{MODEL_TIMEOUT_SECONDS} seconds each. Try again later.",
            file=sys.stderr,
        )
    except httpx2.TransportError as error:
        outcome = f"error: could not connect to Gemini ({error})"
        print(f"\nCould not connect to Gemini: {error}", file=sys.stderr)
    except ModelRateLimitError as error:
        if rate_limit(error).daily:
            outcome = "error: daily quota used up"
            print(
                f"\nToday's Gemini quota for {settings.model} is used up. Try again tomorrow, set another "
                f"model in QUESTBUNNY_MODEL, or enable billing.\n{error}",
                file=sys.stderr,
            )
        else:
            outcome = "error: rate limit reached"
            print(f"\nRate limit reached. Wait a little and try again.\n{error}", file=sys.stderr)
    except ModelError as error:
        outcome = f"error: model request failed ({error})"
        print(f"\nThe model request failed: {error}", file=sys.stderr)

    # A run that failed still keeps what it found: the best valid partial result.
    result = run.result if run else trail.finish_state.result or trail.finish_state.partial(f"The run failed: {outcome}")
    _save(query, settings.model, outcome, trail, result, stats)
    return 0 if outcome == "complete" else 1


def _save(
    query: str, model: str, outcome: str, trail: ResearchTrail, result: ResearchResult | None, stats: RunStats
) -> None:
    """Save the run for later comparison. A failure here never hides the run's result."""
    try:
        path = save_run(
            task=query,
            model=model,
            outcome=outcome,
            trail=trail,
            result=result,
            stats=asdict(stats),
        )
    except OSError as error:
        print(f"\nWarning: the run could not be saved ({error}).", file=sys.stderr)
        return
    print(f"\nRun saved to {path}")
    if result is not None and result.status == "partial" and trail.sources:
        print("To continue it later: python -m questbunny_harness --resume")


if __name__ == "__main__":
    sys.exit(main())
