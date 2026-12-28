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
    received: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        # Claim to be Gemini so DeepAgents applies the profile the real agent uses.
        return {"ls_provider": "google_genai", "ls_model_type": "chat"}

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeModel":
        self.offered_tools.append([tool.name for tool in tools])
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
    """A discovery as the model would send it, with sensible defaults."""
    return {
        "headline": "Octopus arms think",
        "claim": "Much of an octopus's nervous system sits in its arms.",
        "why_interesting": "It suggests a very different kind of mind.",
        "kind": "unusual_phenomenon",
        "source_id": source_id,
        "evidence_quote": quote,
        **fields,
    }


def report(*discoveries: dict[str, Any], summary: str = "Here is what I found.", call_id: str = "report") -> AIMessage:
    """The message a model sends to hand in its ResearchReport."""
    return tool_request("ResearchReport", {"summary": summary, "discoveries": list(discoveries)}, call_id)
