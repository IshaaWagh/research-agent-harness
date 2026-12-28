"""Command line entry point: python -m questbunny_harness "your query"."""

import argparse
import os
import sys
from dataclasses import asdict

import httpx2  # Installed by the Gemini library, which lets its network errors through.
from langchain_core.exceptions import ModelError, ModelRateLimitError, ModelTimeoutError

from questbunny_harness.agent import MODEL_MAX_ATTEMPTS, MODEL_TIMEOUT_SECONDS, build_agent
from questbunny_harness.config import ConfigError, load_settings
from questbunny_harness.runs import save_run
from questbunny_harness.trace import RunResult, RunStats, run_with_trace
from questbunny_harness.trail import ResearchTrail


def main(argv: list[str] | None = None) -> int:
    """Run one research query and return the process exit code.

    0 = a report was handed in, 1 = the run failed or ended without a report,
    2 = bad input or settings. Every run that starts is saved to the runs folder.
    """
    parser = argparse.ArgumentParser(
        prog="python -m questbunny_harness",
        description="Run the QuestBunny research agent on one query and show each step.",
    )
    parser.add_argument("query", help="what to research, in quotes")
    query = parser.parse_args(argv).query.strip()
    if not query:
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

    trail = ResearchTrail()  # one per run: its leads and limits belong to this query only
    stats = RunStats()
    result = None
    try:
        result = run_with_trace(build_agent(settings.model, trail), query, trail, stats)
        outcome = "answered" if result.answered else "no_report"
        if not result.answered:
            print("\nThe run ended without a research report.", file=sys.stderr)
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
        outcome = "error: rate limit reached"
        print(f"\nRate limit reached. Wait a little and try again.\n{error}", file=sys.stderr)
    except ModelError as error:
        outcome = f"error: model request failed ({error})"
        print(f"\nThe model request failed: {error}", file=sys.stderr)

    _save(query, settings.model, outcome, trail, result, stats)
    return 0 if outcome == "answered" else 1


def _save(query: str, model: str, outcome: str, trail: ResearchTrail, result: RunResult | None, stats: RunStats) -> None:
    """Save the run for later comparison. A failure here never hides the run's result."""
    try:
        path = save_run(
            task=query,
            model=model,
            outcome=outcome,
            trail=trail,
            report=result.report if result else None,
            reviewed=result.reviewed if result else None,
            stats=asdict(stats),
        )
    except OSError as error:
        print(f"\nWarning: the run could not be saved ({error}).", file=sys.stderr)
        return
    print(f"\nRun saved to {path}")


if __name__ == "__main__":
    sys.exit(main())
