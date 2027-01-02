"""Builds the research agent. This is the only module that configures DeepAgents."""

import logging
import time

import httpx2
from deepagents import (
    FilesystemMiddleware,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    ProviderProfile,
    create_deep_agent,
    register_harness_profile,
    register_provider_profile,
)
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.middleware.types import AgentMiddleware, hook_config
from google.genai.errors import ServerError
from langchain_core.exceptions import ModelRateLimitError, ModelTimeoutError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph.state import CompiledStateGraph

from questbunny_harness.budget import Limits
from questbunny_harness.config import PROVIDER
from questbunny_harness.prompts import SYSTEM_PROMPT
from questbunny_harness.rate_limits import rate_limit
from questbunny_harness.trail import ResearchTrail, make_tools

RECORD_TOOL = "record_discovery"  # the model proposes a discovery; the application checks it
FINISH_TOOL = "finish"  # the model hands in its outline; the application validates it

MAX_MODEL_CALLS = Limits().max_model_calls  # the default; a run's own limit is trail.budget.limits
MODEL_TIMEOUT_SECONDS = 120
MODEL_MAX_ATTEMPTS = 2

# A 503 means Gemini is overloaded, so the harness waits much longer than the
# library would: up to 4 attempts, with these waits (seconds) between them.
BUSY_STATUS = 503
BUSY_WAITS = (10, 20, 40)
TIMEOUT_STATUS = 504
TIMEOUT_WAIT = 1
# A per-minute rate limit (429) comes with the time to wait; a daily one is not retried.
RATE_LIMIT_WAITS = 3  # at most this many per model call
DEFAULT_RATE_LIMIT_WAIT = 60  # seconds, if Gemini does not say
MIN_RETRY_SECONDS = 10  # don't retry with less run time left than this for the request
# Everything else worth retrying stays with the library (MODEL_MAX_ATTEMPTS): its
# default list, without 503 and 429.
LIBRARY_RETRY_STATUSES = (408, 500, 502, 504, 529)

logger = logging.getLogger(__name__)
_sleep = time.sleep  # tests replace this

# Applied when DeepAgents creates the model from a "google_genai:<model>" string.
# The Gemini library has no timeout by default, so a stalled request would hang.
register_provider_profile(
    PROVIDER,
    ProviderProfile(
        init_kwargs={
            "timeout": MODEL_TIMEOUT_SECONDS,
            # Despite its name, this counts the first attempt too.
            "max_retries": MODEL_MAX_ATTEMPTS,
        }
    ),
)

# DeepAgents looks this profile up by provider when the agent is built.
register_harness_profile(
    PROVIDER,
    HarnessProfile(
        # Without this, DeepAgents adds a subagent and a "task" tool.
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        # FilesystemMiddleware must keep read_file, so hide it from the model.
        excluded_tools=frozenset({"read_file"}),
    ),
)


class ResearchLoopMiddleware(AgentMiddleware):
    """Keeps the loop tool-driven, enforces the budget and lets the application end it.

    - The model must call a tool on every turn, so a run ends only through `finish`
      (or a limit), never through a plain-text answer. Once the application accepts
      the finish, the loop stops before another model call is spent.
    - When the budget is nearly used (the last few model calls, the last minutes, or
      most of the tokens), the model is told to wrap up and is offered only
      record_discovery and finish, so the calls reserved for finishing are not
      spent on more searching.
    - A run past its time or token limit stops with a partial result.
    - If the model calls `finish` in the same reply as record_discovery, the two
      would run side by side and the outline could name a discovery that does not
      exist yet. The finish call is dropped from that reply; the model calls it
      again on the next turn, once the discoveries have IDs. Of several finish calls
      in one reply only the first is kept, so none can slip past the claim check.
    """

    def __init__(self, trail: ResearchTrail):
        super().__init__()
        self._trail = trail
        self._budget = trail.budget

    def wrap_model_call(self, request, handler):
        self._budget.start()
        request = request.override(tool_choice="any")
        response = self._call_with_waits(request, handler)
        self._budget.note_call(_usage(response))
        return response

    def _call_with_waits(self, request, handler):
        """Call the model, waiting and trying again while the run's time limit allows it.

        Two errors are waited out: Gemini being overloaded (503) and its per-minute
        rate limit (429). A used-up daily quota is raised at once. A timeout is
        normally retried by the library; when too little time was left to allow that,
        it is retried here once, with whatever time remains.
        """
        limit = self._budget.limits.max_seconds
        busy, limited, timed_out = 0, 0, 0  # how often each error was waited out on this call
        while True:
            # Checked on every attempt: waiting may have used up the research time.
            reason = self._budget.wrap_up_reason()
            attempt = _wrap_up(request, reason) if reason else request
            left = limit - self._budget.elapsed if busy or limited or timed_out else None
            try:
                return handler(_with_http_options(attempt, left))
            except (ServerError, httpx2.TimeoutException, ModelTimeoutError) as error:
                code = getattr(error, "code", None)
                if code == BUSY_STATUS and busy < len(BUSY_WAITS):
                    wait = BUSY_WAITS[busy]
                    busy += 1
                elif (code == TIMEOUT_STATUS or not isinstance(error, ServerError)) and (
                    not timed_out and _library_attempts(left) == 1
                ):
                    wait = TIMEOUT_WAIT
                    timed_out += 1
                else:
                    raise
                what = f"{'ServerError' if isinstance(error, ServerError) else type(error).__name__}: {error}"
                if not self._time_for(wait):
                    raise
            except ModelRateLimitError as error:
                found = rate_limit(error)
                if found.daily or limited == RATE_LIMIT_WAITS:
                    raise
                wait = (found.wait or DEFAULT_RATE_LIMIT_WAIT) + 1  # a second spare, to be safely past it
                what = "429 rate limit reached"
                limited += 1
                if not self._time_for(wait):
                    raise
            # Same wording as the Gemini library's own message, which the trace understands.
            logger.info("Retrying the model call in %s seconds as it raised %s", wait, what)
            _sleep(wait)

    def _time_for(self, wait: float) -> bool:
        """Whether a wait and another request still fit in the run's time limit."""
        limit = self._budget.limits.max_seconds
        if self._budget.elapsed + wait + MIN_RETRY_SECONDS <= limit:
            return True
        logger.info("Not retrying: too little of the run's %.0f seconds is left.", limit)
        return False

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        if self._trail.finish_state.finished:
            return {"jump_to": "end"}
        reason = self._budget.hard_stop_reason(include_calls=False)
        if reason:
            message = AIMessage(content=f"Run stopped: {reason}.", additional_kwargs={"budget_stop": True})
            return {"jump_to": "end", "messages": [message]}
        return None

    def after_model(self, state, runtime):
        last = state["messages"][-1] if state["messages"] else None
        if not isinstance(last, AIMessage) or len(last.tool_calls) < 2:
            return None
        names = {call["name"] for call in last.tool_calls}
        if FINISH_TOOL in names and RECORD_TOOL in names:
            kept = [call for call in last.tool_calls if call["name"] != FINISH_TOOL]
            flags = {**last.additional_kwargs, "finish_deferred": True}
            return {"messages": [last.model_copy(update={"tool_calls": kept, "additional_kwargs": flags})]}
        finishes = [call for call in last.tool_calls if call["name"] == FINISH_TOOL]
        if len(finishes) > 1:
            kept = [call for call in last.tool_calls if call["name"] != FINISH_TOOL or call is finishes[0]]
            return {"messages": [last.model_copy(update={"tool_calls": kept})]}
        return None


def _library_attempts(seconds_left: float | None) -> int:
    """How often the library may try a request. It may use the full timeout each time,
    plus a short wait in between, so on a retry both attempts must fit in the time left."""
    if seconds_left is None:
        return MODEL_MAX_ATTEMPTS
    timeout = min(MODEL_TIMEOUT_SECONDS, seconds_left)
    return MODEL_MAX_ATTEMPTS if seconds_left >= timeout * MODEL_MAX_ATTEMPTS + 5 else 1


def _with_http_options(request, seconds_left: float | None):
    """Leave 503s and 429s to the harness and, on a retry, keep the request within the run's time limit."""
    options = {}
    if seconds_left is not None:
        options["timeout"] = int(min(MODEL_TIMEOUT_SECONDS, seconds_left) * 1000)  # milliseconds
    options["retry_options"] = {
        "attempts": _library_attempts(seconds_left),
        "http_status_codes": list(LIBRARY_RETRY_STATUSES),
    }
    return request.override(model_settings={**request.model_settings, "http_options": options})


WRAP_UP_TOOLS = (RECORD_TOOL, FINISH_TOOL)


def _wrap_up(request, reason: str):
    """The request for a wrap-up turn: only record_discovery and finish, plus a notice."""
    tools = [t for t in request.tools if _tool_name(t) in WRAP_UP_TOOLS]
    notice = (
        f"\n\nBUDGET NOTICE: the {reason} is nearly used up. Searching and reading are no longer "
        "available. Record any discoveries you still want to keep, then call finish now."
    )
    old = request.system_message
    if old is None:
        system = SystemMessage(content=notice.strip())
    elif isinstance(old.content, str):
        system = SystemMessage(content=old.content + notice)
    else:
        system = SystemMessage(content=[*old.content, {"type": "text", "text": notice}])
    return request.override(tools=tools, system_message=system)


def _tool_name(tool) -> str | None:
    return tool.get("name") if isinstance(tool, dict) else getattr(tool, "name", None)


def _usage(response) -> dict | None:
    """Token usage reported on the model's reply, if any."""
    for message in reversed(getattr(response, "result", None) or []):
        if isinstance(message, AIMessage) and message.usage_metadata:
            return dict(message.usage_metadata)
    return None


def build_agent(model: str | BaseChatModel, trail: ResearchTrail | None = None) -> CompiledStateGraph:
    """Build a single agent that researches, records discoveries and finishes with an outline.

    Its tools are record_plan, search_web, search_scholarly, read_page, record_discovery and finish. The result
    is not read from the model's reply: the application builds it from its own
    state (`trail.finish_state.result`). Build a new agent with a new trail for each run.

    Args:
        model: A "google_genai:<model>" string, or a chat model object that
            reports "google_genai" as its provider. Other providers would not
            pick up the profile above and would expose extra tools.
        trail: Records this run's searches, reads and leads, and enforces the
            per-run limits. Build a new agent with a new trail for each run.
    """
    trail = trail if trail is not None else ResearchTrail()
    return create_deep_agent(
        model=model,
        tools=make_tools(trail),
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            # Replaces the default, removing every other built-in file tool.
            FilesystemMiddleware(tools=["read_file"]),
            # Forces a tool call each turn, enforces the budget and stops the loop once finish is accepted.
            ResearchLoopMiddleware(trail),
            # The hard backstop on model calls.
            ModelCallLimitMiddleware(run_limit=trail.budget.limits.max_model_calls, exit_behavior="end"),
        ],
    )
