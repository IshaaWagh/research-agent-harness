"""Tests for timeouts and retries, using the real Gemini library.

Requests go to a small fake server on this computer, never to Google.
"""

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from deepagents import ProviderProfile, register_provider_profile

from questbunny_harness import __main__ as cli
from questbunny_harness.agent import MODEL_MAX_ATTEMPTS, MODEL_TIMEOUT_SECONDS
from questbunny_harness.config import PROVIDER

FAKE_KEY = "fake-key-that-must-stay-hidden"
STALL = "stall"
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


def test_limits_are_the_agreed_values():
    assert (MODEL_TIMEOUT_SECONDS, MODEL_MAX_ATTEMPTS) == (120, 2)


def test_failing_request_is_tried_twice_with_a_120_second_timeout(gemini, capsys):
    gemini.replies = [BUSY]

    assert cli.main(["hi"]) == 1

    # The library tells the server how long it is willing to wait.
    assert [r["X-Server-Timeout"] for r in gemini.requests] == ["120", "120"]
    output = capsys.readouterr()
    assert "The model request failed: 503" in output.err
    assert FAKE_KEY not in output.out + output.err


def test_second_attempt_can_succeed(gemini, capsys):
    gemini.replies = [BUSY, ANSWER]

    # Exit 1: insufficient evidence is an honest result, but only a complete one exits 0.
    assert cli.main(["hi"]) == 1
    assert len(gemini.requests) == 2
    output = capsys.readouterr().out
    # The real Gemini library's retry message reaches the trace.
    assert "=== RETRY ===\nGemini request failed (ServerError: 503 UNAVAILABLE" in output
    assert "retries:     1" in output
    assert "Hi, nothing to research." in output.split("=== RESULT: INSUFFICIENT_EVIDENCE")[1]


def test_real_gemini_request_offers_the_four_tools_and_requires_a_tool_call(gemini, capsys):
    gemini.replies = [ANSWER]

    cli.main(["hi"])

    [body] = gemini.bodies
    declared = {f["name"]: f for tool in body["tools"] for f in tool.get("functionDeclarations", [])}
    assert set(declared) == {"search_web", "read_page", "record_discovery", "finish"}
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
