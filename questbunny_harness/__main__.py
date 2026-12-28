"""Command line entry point: python -m questbunny_harness "your query"."""

import argparse
import os
import sys

import httpx2  # Installed by the Gemini library, which lets its network errors through.
from langchain_core.exceptions import ModelError, ModelRateLimitError, ModelTimeoutError

from questbunny_harness.agent import MODEL_MAX_ATTEMPTS, MODEL_TIMEOUT_SECONDS, build_agent
from questbunny_harness.config import ConfigError, load_settings
from questbunny_harness.trace import run_with_trace
from questbunny_harness.trail import ResearchTrail


def main(argv: list[str] | None = None) -> int:
    """Run one research query and return the process exit code.

    0 = answered, 1 = the run failed or was stopped, 2 = bad input or settings.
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
    try:
        answered = run_with_trace(build_agent(settings.model, trail), query, trail)
    except (httpx2.TimeoutException, ModelTimeoutError):
        print(
            f"\nTimeout: Gemini did not respond after {MODEL_MAX_ATTEMPTS} attempts of up to "
            f"{MODEL_TIMEOUT_SECONDS} seconds each. Try again later.",
            file=sys.stderr,
        )
        return 1
    except httpx2.TransportError as error:
        print(f"\nCould not connect to Gemini: {error}", file=sys.stderr)
        return 1
    except ModelRateLimitError as error:
        print(f"\nRate limit reached. Wait a little and try again.\n{error}", file=sys.stderr)
        return 1
    except ModelError as error:
        print(f"\nThe model request failed: {error}", file=sys.stderr)
        return 1
    return 0 if answered else 1


if __name__ == "__main__":
    sys.exit(main())
