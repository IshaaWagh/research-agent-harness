"""Tests for timeouts and retries, using the real Gemini library.

Requests go to a small fake server on this computer, never to Google.
"""

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import httpx2
import pytest
from deepagents import ProviderProfile, register_provider_profile
from google.genai.errors import ClientError, ServerError

from questbunny_harness import __main__ as cli
from questbunny_harness import agent
from questbunny_harness import budget as budget_module
from questbunny_harness.agent import BUSY_WAITS, MODEL_MAX_ATTEMPTS, MODEL_TIMEOUT_SECONDS
from questbunny_harness.config import PROVIDER
from questbunny_harness.rate_limits import RateLimit, rate_limit
from questbunny_harness.trail import ResearchTrail

FAKE_KEY = "fake-key-that-must-stay-hidden"
STALL = "stall"


def limited(quota, delay="37s"):
    """A 429 as Gemini sends it, for a quota such as PerMinute or PerDay."""
    details = [
        {"@type": "type.googleapis.com/google.rpc.Help", "links": []},
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
            {"quotaId": f"GenerateRequests{quota}PerProjectPerModel-FreeTier", "quotaValue": "5"}]},
    ]
    if delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay})
    return (429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED", "details": details}})


LATE = (504, {"error": {"code": 504, "message": "late", "status": "DEADLINE_EXCEEDED"}})
BUSY = (503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}})
# The agent must end by calling the finish function. This one says the evidence is insufficient.
FINISH_CALL = {"functionCall": {"name": "finish", "args": {"insufficient_evidence_reason": "Hi, nothing to research."}}}
ANSWER = (
    200,
    {"candidates": [{"content": {"role": "model", "parts": [FINISH_CALL]}, "finishReason": "STOP"}]},
)


@pytest.fixture
def gemini(monkeypatch):
    """Start a fake Gemini. `replies` is its script; the last reply repeats."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            server.requests.append(dict(self.headers))
            server.bodies.append(json.loads(body))
            reply = server.replies.pop(0) if len(server.replies) > 1 else server.replies[0]
            if reply == STALL:
                time.sleep(1)  # Longer than the shortened timeout below.
                return
            status, body = reply
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    server.bodies = []
    server.replies = []
    Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("GOOGLE_API_KEY", FAKE_KEY)
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def short_timeout():
    """Shorten the timeout so the test does not wait 120 seconds, then restore it."""
    register_provider_profile(PROVIDER, ProviderProfile(init_kwargs={"timeout": 0.3}))
    yield
    register_provider_profile(
        PROVIDER, ProviderProfile(init_kwargs={"timeout": MODEL_TIMEOUT_SECONDS})
    )


@pytest.fixture
def waits(monkeypatch):
    """Record the waits and move the run's clock forward instead of sleeping."""
    made = []
    offset = [0.0]
    real_init = budget_module.Budget.__init__

    def init(self, limits=None, clock=None):
        real_init(self, limits, clock=lambda: offset[0])

    def sleep(seconds):
        made.append(seconds)
        offset[0] += seconds

    monkeypatch.setattr(budget_module.Budget, "__init__", init)
    monkeypatch.setattr(agent, "_sleep", sleep)
    return made


def test_limits_are_the_agreed_values():
    assert (MODEL_TIMEOUT_SECONDS, MODEL_MAX_ATTEMPTS) == (120, 2)
    assert BUSY_WAITS == (10, 20, 40)


def test_failing_request_is_tried_twice_with_a_120_second_timeout(gemini, waits, capsys):
    gemini.replies = [LATE]

    assert cli.main(["hi"]) == 1

    # The library tells the server how long it is willing to wait.
    assert [r["X-Server-Timeout"] for r in gemini.requests] == ["120", "120"]
    output = capsys.readouterr()
    assert waits == []  # the long waits are only for 503s
    assert "The model request failed: 504" in output.err
    assert FAKE_KEY not in output.out + output.err


def test_second_attempt_can_succeed(gemini, waits, capsys):
    gemini.replies = [BUSY, ANSWER]

    # Exit 1: insufficient evidence is an honest result, but only a complete one exits 0.
    assert cli.main(["hi"]) == 1
    assert len(gemini.requests) == 2 and waits == [10]
    output = capsys.readouterr().out
    assert "=== RETRY ===\nGemini request failed (ServerError: 503 UNAVAILABLE" in output
    assert "retries:     1" in output
    assert "Hi, nothing to research." in output.split("=== RESULT: INSUFFICIENT_EVIDENCE")[1]


def test_real_gemini_request_offers_the_six_tools_and_requires_a_tool_call(gemini, capsys):
    gemini.replies = [ANSWER]

    cli.main(["hi"])

    [body] = gemini.bodies
    declared = {f["name"]: f for tool in body["tools"] for f in tool.get("functionDeclarations", [])}
    assert set(declared) == {"record_plan", "search_web", "search_scholarly", "read_page", "record_discovery", "finish"}
    planned = declared["record_plan"]["parameters"]["properties"]
    assert "unanswered_question" in planned["seeking"]["items"]["enum"]
    assert "archive" in planned["source_types"]["items"]["enum"]
    assert "evidence_quote" in declared["record_discovery"]["parameters"]["properties"]
    sections = declared["finish"]["parameters"]["properties"]["sections"]["items"]["properties"]
    assert {"discovery_ids", "depends_on", "structure"} <= set(sections)
    assert "insufficient_evidence_reason" in declared["finish"]["parameters"]["properties"]
    assert body["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"


def test_stalled_request_times_out_with_a_clear_message(gemini, short_timeout, capsys):
    gemini.replies = [STALL]

    assert cli.main(["hi"]) == 1

    assert len(gemini.requests) == 2
    output = capsys.readouterr()
    assert "Timeout: Gemini did not respond after 2 attempts" in output.err
    assert "retries:     1" in output.out
    assert FAKE_KEY not in output.out + output.err


def test_unreachable_server_is_reported(gemini, monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "http://127.0.0.1:1")

    assert cli.main(["hi"]) == 1
    assert "Could not connect to Gemini" in capsys.readouterr().err
    assert gemini.requests == []


def test_a_deferred_finish_is_not_sent_back_to_gemini(gemini, capsys):
    """Gemini requires each function call in the history to have exactly one response."""
    record_call = {"functionCall": {"name": "record_discovery", "args": {
        "headline": "Arms think", "claim": "Arms hold many of an octopus's neurons.",
        "why_interesting": "It is a different kind of mind.", "kind": "niche_detail", "source_id": "Wnope",
        "evidence_quote": "about two thirds of its neurons are in its arms",
    }}, "thoughtSignature": "c2lnbmF0dXJl"}
    both = (200, {
        "candidates": [{"content": {"role": "model", "parts": [record_call, FINISH_CALL]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 70, "candidatesTokenCount": 7, "totalTokenCount": 77},
    })
    gemini.replies = [both, ANSWER]

    cli.main(["hi"])

    assert len(gemini.bodies) == 2  # the deferred finish did not end the run
    parts = [part for content in gemini.bodies[1]["contents"] for part in content["parts"]]
    assert [p["functionCall"]["name"] for p in parts if "functionCall" in p] == ["record_discovery"]
    assert [p["functionResponse"]["name"] for p in parts if "functionResponse" in p] == ["record_discovery"]
    assert [p["thoughtSignature"] for p in parts if "functionCall" in p] == ["c2lnbmF0dXJl"]
    assert "tokens:      70 in, 7 out" in capsys.readouterr().out


# --- Waiting out a busy Gemini (503) ---


def test_a_busy_gemini_is_tried_four_times_with_growing_waits(gemini, waits, capsys):
    gemini.replies = [BUSY]

    assert cli.main(["hi"]) == 1

    assert len(gemini.requests) == 4  # not multiplied by the library's own retries
    assert waits == [10, 20, 40]
    output = capsys.readouterr()
    assert "Trying again in 40 seconds" in output.out and "retries:     3" in output.out
    assert "The model request failed: 503" in output.err
    assert "=== RESULT: PARTIAL" in output.out
    assert FAKE_KEY not in output.out + output.err


def test_the_fourth_attempt_can_succeed(gemini, waits, capsys):
    gemini.replies = [BUSY, BUSY, BUSY, ANSWER]
    cli.main(["hi"])
    assert waits == [10, 20, 40]
    output = capsys.readouterr().out
    assert "=== RESULT: INSUFFICIENT_EVIDENCE" in output
    assert "budget:      1 of 20 model calls" in output  # retries are not extra model calls


def test_no_retry_is_started_that_cannot_fit_in_the_time_limit(gemini, waits, monkeypatch, capsys):
    monkeypatch.setenv("QUESTBUNNY_MAX_SECONDS", "125")
    monkeypatch.setattr(agent, "BUSY_WAITS", (40, 50, 60))
    gemini.replies = [BUSY]

    assert cli.main(["hi"]) == 1

    assert waits == [40, 50]  # 90 s used; another 60 s would pass the limit
    # Each retry's timeout is cut to the time left.
    assert [r["X-Server-Timeout"] for r in gemini.requests] == ["120", "85", "35"]
    output = capsys.readouterr().out
    assert "=== NO RETRY ===" in output and "retries:     2" in output
    assert "=== RESULT: PARTIAL" in output


def test_a_retry_after_the_research_time_ran_out_only_offers_finishing(gemini, waits, monkeypatch):
    monkeypatch.setenv("QUESTBUNNY_MAX_SECONDS", "125")  # wrap-up starts at 5 s, so after the first wait
    gemini.replies = [BUSY, ANSWER]
    cli.main(["hi"])
    names = [{f["name"] for t in b["tools"] for f in t["functionDeclarations"]} for b in gemini.bodies]
    assert "search_web" in names[0] and names[1] == {"record_discovery", "finish"}


@pytest.mark.parametrize("left, timeout_ms, attempts", [(590, 120_000, 2), (200, 120_000, 1), (35.5, 35_500, 1)])
def test_library_retries_inside_a_retry_also_fit_the_time_left(left, timeout_ms, attempts):
    class Request:
        model_settings = {"kept": 1}

        def override(self, **changes):
            return changes["model_settings"]

    settings = agent._with_http_options(Request(), left)
    assert settings["kept"] == 1
    assert settings["http_options"]["timeout"] == timeout_ms
    assert settings["http_options"]["retry_options"]["attempts"] == attempts
    assert 503 not in settings["http_options"]["retry_options"]["http_status_codes"]


# --- Rate limits (429) ---


def test_a_per_minute_limit_is_waited_out_as_long_as_gemini_asks(gemini, waits, capsys):
    gemini.replies = [limited("PerMinute", "37.473s"), ANSWER]
    cli.main(["hi"])
    assert waits == [39] and len(gemini.requests) == 2  # rounded up, plus one spare second
    output = capsys.readouterr().out
    assert "Trying again in 39 seconds" in output and "=== RESULT: INSUFFICIENT_EVIDENCE" in output


def test_a_used_up_daily_quota_stops_at_once_and_says_so(gemini, waits, capsys):
    gemini.replies = [limited("PerDay", "30s")]  # not waited for, however short the delay
    assert cli.main(["hi"]) == 1
    assert waits == [] and len(gemini.requests) == 1
    output = capsys.readouterr()
    assert "Today's Gemini quota for google_genai:" in output.err
    assert "=== RESULT: PARTIAL" in output.out and FAKE_KEY not in output.out + output.err


def test_a_rate_limit_that_never_clears_is_given_up_on(gemini, waits, capsys):
    gemini.replies = [limited("PerMinute", None)]
    assert cli.main(["hi"]) == 1
    assert waits == [61] * 3 and len(gemini.requests) == 4
    assert "Rate limit reached" in capsys.readouterr().err


def test_a_rate_limit_wait_that_does_not_fit_is_not_started(gemini, waits, capsys):
    gemini.replies = [limited("PerMinute", "595s")]
    assert cli.main(["hi"]) == 1
    assert waits == [] and "=== NO RETRY ===" in capsys.readouterr().out


def test_busy_and_rate_limit_waits_are_counted_separately(gemini, waits):
    gemini.replies = [BUSY, limited("PerMinute", "5s"), BUSY, ANSWER]
    cli.main(["hi"])
    assert waits == [10, 6, 20]


@pytest.mark.parametrize("error", [ValueError("x"), ClientError(429, {}), ClientError(429, {"error": {"details": "odd"}})])
def test_an_unclear_rate_limit_error_is_read_safely(error):
    assert rate_limit(error) == RateLimit(daily=False, wait=None)


# --- A timeout late in the run ---


def test_a_late_timeout_is_retried_once_to_finish(gemini, waits, monkeypatch, capsys):
    monkeypatch.setenv("QUESTBUNNY_MAX_SECONDS", "130")  # wrap-up starts at 10 s, after the first wait
    gemini.replies = [BUSY, LATE, ANSWER]
    cli.main(["hi"])
    assert waits == [10, 1] and len(gemini.requests) == 3
    names = {f["name"] for t in gemini.bodies[2]["tools"] for f in t["functionDeclarations"]}
    assert names == {"record_discovery", "finish"}
    assert "=== RESULT: INSUFFICIENT_EVIDENCE" in capsys.readouterr().out


def test_a_second_late_timeout_ends_the_run(gemini, waits, monkeypatch, capsys):
    monkeypatch.setenv("QUESTBUNNY_MAX_SECONDS", "130")
    gemini.replies = [BUSY, LATE]
    assert cli.main(["hi"]) == 1
    assert waits == [10, 1] and len(gemini.requests) == 3
    assert "=== RESULT: PARTIAL" in capsys.readouterr().out


def test_an_early_timeout_is_left_to_the_library(gemini, waits):
    gemini.replies = [BUSY, LATE]  # plenty of time left, so the library makes its usual two attempts
    cli.main(["hi"])
    assert waits == [10] and len(gemini.requests) == 3


def test_a_dropped_slow_connection_late_in_the_run_is_retried_too(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(agent, "_sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    budget = budget_module.Budget(budget_module.Limits(max_seconds=200.0), clock=lambda: clock[0])
    budget.start()

    class Request:
        tools, system_message, model_settings = [], None, {}

        def override(self, **changes):
            return self

    replies = [ServerError(503, {}), httpx2.ReadTimeout("slow"), "answer"]

    def handler(request):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    middleware = agent.ResearchLoopMiddleware(ResearchTrail(budget=budget))
    assert middleware._call_with_waits(Request(), handler) == "answer"
    assert clock[0] == 11
