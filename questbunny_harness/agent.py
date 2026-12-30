"""Builds the research agent. This is the only module that configures DeepAgents."""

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
from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from questbunny_harness.config import PROVIDER
from questbunny_harness.prompts import SYSTEM_PROMPT
from questbunny_harness.trail import ResearchTrail, make_tools

RECORD_TOOL = "record_discovery"  # the model proposes a discovery; the application checks it
FINISH_TOOL = "finish"  # the model hands in its outline; the application validates it

MAX_MODEL_CALLS = 8
MODEL_TIMEOUT_SECONDS = 120
MODEL_MAX_ATTEMPTS = 2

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
    """Keeps the loop tool-driven and lets the application end it.

    The model must call a tool on every turn, so a run ends only through `finish`
    (or a limit), never through a plain-text answer. Once the application accepts
    the finish, the loop stops before another model call is spent.
    """

    def __init__(self, trail: ResearchTrail):
        super().__init__()
        self._trail = trail

    def wrap_model_call(self, request, handler):
        return handler(request.override(tool_choice="any"))

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        if self._trail.finish_state.finished:
            return {"jump_to": "end"}
        return None


def build_agent(model: str | BaseChatModel, trail: ResearchTrail | None = None) -> CompiledStateGraph:
    """Build a single agent that researches, records discoveries and finishes with an outline.

    Its tools are search_web, read_page, record_discovery and finish. The result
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
            # Forces a tool call each turn and stops the loop once finish is accepted.
            ResearchLoopMiddleware(trail),
            # Stops a confused agent from looping and using up quota.
            ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="end"),
        ],
    )
