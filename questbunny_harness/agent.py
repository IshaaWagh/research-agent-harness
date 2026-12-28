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
from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from questbunny_harness.config import PROVIDER
from questbunny_harness.prompts import SYSTEM_PROMPT
from questbunny_harness.trail import ResearchTrail, make_tools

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


def build_agent(model: str | BaseChatModel, trail: ResearchTrail | None = None) -> CompiledStateGraph:
    """Build a single agent whose only visible tools are search_web and read_page.

    Args:
        model: A "google_genai:<model>" string, or a chat model object that
            reports "google_genai" as its provider. Other providers would not
            pick up the profile above and would expose extra tools.
        trail: Records this run's searches, reads and leads, and enforces the
            per-run limits. Build a new agent with a new trail for each run.
    """
    return create_deep_agent(
        model=model,
        tools=make_tools(trail if trail is not None else ResearchTrail()),
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            # Replaces the default, removing every other built-in file tool.
            FilesystemMiddleware(tools=["read_file"]),
            # Stops a confused agent from looping and using up quota.
            ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="end"),
        ],
    )
