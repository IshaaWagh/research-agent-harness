"""The limits that bound one run, and the counters that track them.

The application owns these limits; the model cannot change them. They are:

- searches, page reads and distinct sources (enforced by the research trail)
- model calls (the hard stop is a middleware; this module also reserves the last
  few calls for finishing)
- wall-clock time and, when Gemini reports it, tokens

When a limit is close, the run enters **wrap-up**: the middleware stops offering
search and read, tells the model to record what it has and call `finish`, and
keeps the calls it needs for the finish and its corrections. A hard stop (time,
tokens, or the call limit) ends the run with a partial result.

Time is checked between model calls, so one slow call can overshoot the limit by
up to its own timeout.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

from questbunny_harness.schemas import MAX_CORRECTIONS

MIN_CALL_SECONDS = 30.0  # time an optional extra model call should have
WRAP_UP_TOKEN_SHARE = 0.8  # wrap up once this share of the token limit is used


@dataclass(frozen=True)
class Limits:
    """The configurable limits. The defaults are the agreed initial values."""

    max_searches: int = 8  # a wide search with seeds costs 2 Tavily credits
    max_reads: int = 6
    max_model_calls: int = 20
    max_seconds: float = 600.0
    max_sources: int = 60  # distinct sources the model is shown
    max_tokens: int | None = None  # input + output, only enforced if Gemini reports usage
    reserve_calls: int = 2 + MAX_CORRECTIONS  # kept for finish, the claim check and the corrections
    reserve_seconds: float = 120.0  # wrap up this long before the time limit

    def __post_init__(self) -> None:
        for name in ("max_searches", "max_reads", "max_model_calls", "max_sources", "reserve_calls"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")
        if self.max_seconds <= 0 or self.reserve_seconds < 0:
            raise ValueError("max_seconds must be positive and reserve_seconds cannot be negative.")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("max_tokens must be positive when set.")
        if self.reserve_calls >= self.max_model_calls:
            raise ValueError("reserve_calls must be smaller than max_model_calls.")
        if self.reserve_seconds >= self.max_seconds:
            raise ValueError("reserve_seconds must be smaller than max_seconds.")


class Budget:
    """One run's counters for model calls, time and tokens, with its limits."""

    def __init__(self, limits: Limits | None = None, clock: Callable[[], float] = time.monotonic):
        self.limits = limits or Limits()
        self._clock = clock
        self._started: float | None = None
        self.model_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.tokens_reported = False  # False until Gemini reports usage at least once
        self.wrap_up: str | None = None  # why wrap-up began, once it has
        self.stopped: str | None = None  # why the run was stopped, once it was

    def start(self) -> None:
        """Start the clock. Called before the first model call."""
        if self._started is None:
            self._started = self._clock()

    @property
    def elapsed(self) -> float:
        return 0.0 if self._started is None else self._clock() - self._started

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def note_call(self, usage: dict | None) -> None:
        """Count one finished model call and its token usage, if reported."""
        self.model_calls += 1
        if usage:
            self.tokens_reported = True
            self.input_tokens += int(usage.get("input_tokens") or 0)
            self.output_tokens += int(usage.get("output_tokens") or 0)

    def wrap_up_reason(self) -> str | None:
        """Why the run should wrap up now, or None. Remembers the first reason."""
        limits = self.limits
        reason = None
        if self.model_calls >= limits.max_model_calls - limits.reserve_calls:
            reason = f"model-call budget ({self.model_calls} of {limits.max_model_calls} used)"
        elif self.elapsed >= limits.max_seconds - limits.reserve_seconds:
            reason = f"time budget ({self.elapsed:.0f} of {limits.max_seconds:.0f} seconds used)"
        elif limits.max_tokens and self.total_tokens >= limits.max_tokens * WRAP_UP_TOKEN_SHARE:
            reason = f"token budget ({self.total_tokens:,} of {limits.max_tokens:,} used)"
        if reason and self.wrap_up is None:
            self.wrap_up = reason
        return reason

    def can_afford_call(self) -> bool:
        """Whether another, optional model call still fits in every limit."""
        limits = self.limits
        return (
            self.model_calls < limits.max_model_calls
            and self.elapsed + MIN_CALL_SECONDS <= limits.max_seconds
            and not (limits.max_tokens and self.total_tokens >= limits.max_tokens)
        )

    def hard_stop_reason(self, *, include_calls: bool = True) -> str | None:
        """Why no further model call may be made, or None. Remembers the first reason.

        The model-call limit is also enforced by ModelCallLimitMiddleware, so the loop
        middleware asks with include_calls=False and only describes it afterwards."""
        limits = self.limits
        reason = None
        if self.elapsed >= limits.max_seconds:
            reason = f"time limit ({limits.max_seconds:.0f} seconds) reached"
        elif limits.max_tokens and self.total_tokens >= limits.max_tokens:
            reason = f"token limit ({limits.max_tokens:,}) reached"
        elif include_calls and self.model_calls >= limits.max_model_calls:
            reason = f"model-call limit ({limits.max_model_calls}) reached"
        if reason and self.stopped is None:
            self.stopped = reason
        return reason

    def exhausted_reason(self) -> str | None:
        """The limit that ended the run, whichever enforced it, or None."""
        return self.stopped or self.hard_stop_reason()

    def snapshot(self) -> dict:
        """Everything worth saving about the budget, as plain data."""
        return {
            "model_calls": self.model_calls,
            "seconds": round(self.elapsed, 1),
            "input_tokens": self.input_tokens if self.tokens_reported else None,
            "output_tokens": self.output_tokens if self.tokens_reported else None,
            "wrap_up": self.wrap_up,
            "stopped": self.stopped,
            "limits": {
                "max_searches": self.limits.max_searches,
                "max_reads": self.limits.max_reads,
                "max_model_calls": self.limits.max_model_calls,
                "max_seconds": self.limits.max_seconds,
                "max_sources": self.limits.max_sources,
                "max_tokens": self.limits.max_tokens,
            },
        }
