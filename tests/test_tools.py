"""Tests for the local source search. No model, network or API key is used."""

import json

import pytest
from langchain_core.tools import tool

from questbunny_harness.tools import (
    MAX_RESULTS,
    PROVENANCE_NOTICE,
    SOURCES_PATH,
    search_sources,
)

DATASET = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))


def test_dataset_does_not_claim_automated_verification():
    assert DATASET["provenance"] == "manually_curated"
    assert DATASET["automated_verification"] is False


@pytest.mark.parametrize("record", DATASET["records"], ids=lambda r: r["title"])
def test_every_record_is_complete(record):
    for field in ("title", "evidence", "source_title", "source_url"):
        assert isinstance(record[field], str) and record[field].strip()
    assert record["source_url"].startswith("https://")
    assert record["keywords"]


def test_match_returns_evidence_url_and_provenance():
    result = search_sources("octopus")

    assert result["status"] == "ok"
    assert result["provenance_notice"] == PROVENANCE_NOTICE
    [source] = result["sources"]
    assert "neurons" in source["evidence"]
    assert source["source_url"] == "https://en.wikipedia.org/wiki/Octopus"


def test_search_ignores_case_and_punctuation():
    assert search_sources("OCTOPUS?!") == search_sources("octopus")


def test_best_match_comes_first():
    result = search_sources("unsolved space mystery")
    assert result["sources"][0]["title"] == "The Wow! signal has never been explained"


def test_results_are_limited():
    matching = [r for r in DATASET["records"] if "mystery" in r["keywords"]]
    assert len(matching) > MAX_RESULTS
    assert len(search_sources("mystery")["sources"]) == MAX_RESULTS


@pytest.mark.parametrize("query", ["quantum sandwiches", "what is the", ""])
def test_no_match_is_reported_without_raising(query):
    result = search_sources(query)
    assert result["status"] == "no_match"
    assert "No matching sources" in result["message"]
    assert result["sources"] == []


def test_langchain_can_describe_and_run_the_tool():
    """LangChain turns the function's name, hints and docstring into a tool."""
    wrapped = tool(search_sources)
    assert wrapped.name == "search_sources"
    assert list(wrapped.args) == ["query"]
    assert "curated sources" in wrapped.description
    assert wrapped.invoke({"query": "venus"})["status"] == "ok"
