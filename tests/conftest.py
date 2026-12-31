"""Keeps every test independent of your real settings and API key."""

import pytest

from questbunny_harness import config, page_reader, runs, web_search

VARIABLES = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "QUESTBUNNY_MODEL",
    "GOOGLE_GEMINI_BASE_URL",
    "TAVILY_API_KEY",
    "MARGINALIA_API_KEY",
    "OPENALEX_API_KEY",
    "QUESTBUNNY_MAX_SEARCHES",
    "QUESTBUNNY_MAX_READS",
    "QUESTBUNNY_MAX_MODEL_CALLS",
    "QUESTBUNNY_MAX_SECONDS",
    "QUESTBUNNY_MAX_SOURCES",
    "QUESTBUNNY_MAX_TOKENS",
)


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    """Hide real variables and point at a .env file that does not exist."""
    for name in VARIABLES:
        # Setting first makes monkeypatch clean up values that .env tests load.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setattr(web_search, "SEEDS_PATH", tmp_path / "niche_seeds.json")
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")  # never write into the project


@pytest.fixture(autouse=True)
def no_real_web_requests(monkeypatch):
    """Any search request a test forgets to fake fails instead of reaching the internet."""

    def refuse(request):
        raise AssertionError(f"Unexpected real request to {request.url.host}")

    monkeypatch.setattr(web_search, "_transport", web_search.httpx2.MockTransport(refuse))
    monkeypatch.setattr(page_reader, "_transport", page_reader.httpx2.MockTransport(refuse))

    def refuse_dns(host, port):
        raise AssertionError(f"Unexpected real DNS lookup of {host}")

    monkeypatch.setattr(page_reader, "_resolve", refuse_dns)
    monkeypatch.setattr(page_reader, "_robots_cache", {})
