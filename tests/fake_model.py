"""A scripted stand-in for Gemini. It makes no network calls."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class FakeModel(BaseChatModel):
    """Replies with `script` in order and records what the agent sent it."""

    script: list[AIMessage]
    offered_tools: list[list[str]] = Field(default_factory=list)
    tool_choices: list[Any] = Field(default_factory=list)
    received: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        # Claim to be Gemini so DeepAgents applies the profile the real agent uses.
        return {"ls_provider": "google_genai", "ls_model_type": "chat"}

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeModel":
        self.offered_tools.append([tool.name for tool in tools])
        self.tool_choices.append(kwargs.get("tool_choice"))
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        reply = self.script[len(self.received)]
        self.received.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=reply)])


def tool_request(name: str, args: dict[str, Any], call_id: str = "call_1") -> AIMessage:
    """Build the message a model sends when it wants a tool to run."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def discovery(source_id: str, quote: str, **fields: Any) -> dict[str, Any]:
    """A discovery as the model would propose it, with sensible defaults."""
    return {
        "headline": "Octopus arms think",
        "claim": "Much of an octopus's nervous system sits in its arms.",
        "why_interesting": "It suggests a very different kind of mind.",
        "kind": "unusual_phenomenon",
        "source_id": source_id,
        "evidence_quote": quote,
        **fields,
    }


def plan(call_id: str = "plan", **fields: Any) -> AIMessage:
    """The message a model sends to record its plan."""
    return tool_request("record_plan", {
        "understanding": "How an animal with no central command makes decisions.",
        "tags": ["octopus", "animal minds"],
        "search_intent": "find surprising findings with primary sources",
        "angles": ["What can an arm do on its own?"],
        "seeking": ["unusual_phenomenon"],
        "source_types": ["scholarly", "niche_site"],
        **fields,
    }, call_id)


def record(source_id: str, quote: str, call_id: str = "rec", **fields: Any) -> AIMessage:
    """The message a model sends to record one discovery."""
    return tool_request("record_discovery", discovery(source_id, quote, **fields), call_id)


def section(section_id: str, *discovery_ids: str, **fields: Any) -> dict[str, Any]:
    """A section as the model would send it."""
    return {
        "id": section_id,
        "purpose": f"Purpose of {section_id}.",
        "structure": "story",
        "discovery_ids": list(discovery_ids),
        "depends_on": [],
        **fields,
    }


def direction(destination: str, discovery_id: str = "D1", **fields: Any) -> dict[str, Any]:
    """A way to continue, as the model would send it."""
    return {
        "destination": destination,
        "connection": f"It follows from {discovery_id}.",
        "from_discovery_id": discovery_id,
        **fields,
    }


def outline(*sections: dict[str, Any], uncertainties: list[str] | None = None, **fields: Any) -> dict[str, Any]:
    """The arguments of a finish call. The opening section is the first one unless set."""
    return {
        "subject": "How octopuses think",
        "angle": "Where the thinking happens",
        "opening_section_id": sections[0]["id"] if sections else "",
        "sections": list(sections),
        "conclusion": {"takeaway": "Octopus minds are spread out.", "uncertainties": uncertainties or []},
        "directions": [direction("How do squid change colour?"), direction("Robots with soft arms")],
        **fields,
    }


def finish(args: dict[str, Any] | None = None, call_id: str = "fin", **fields: Any) -> AIMessage:
    """The message a model sends to finish. With no outline, finishes with only the given fields."""
    return tool_request("finish", {**(args or {}), **fields}, call_id)


def checked(message: AIMessage, *discovery_ids: str, call_id: str = "checked", checks: Any = None) -> AIMessage:
    """The same finish again, after the claim check: every claim kept, unless `checks` says otherwise."""
    verdicts = checks or [{"discovery_id": d} for d in discovery_ids or ("D1", "D2")]
    return tool_request("finish", {**message.tool_calls[0]["args"], "claim_checks": verdicts}, call_id)
