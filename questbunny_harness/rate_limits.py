"""Reads Gemini's rate-limit errors (HTTP 429), which say which limit was hit and how long to wait."""

import math
import re
from dataclasses import dataclass

from google.genai.errors import ClientError

_DELAY = re.compile(r"^(\d+(?:\.\d+)?)s$")


@dataclass(frozen=True)
class RateLimit:
    daily: bool  # the day's quota is used up, so waiting within a run cannot help
    wait: int | None  # whole seconds until Gemini will answer again, if it said


def rate_limit(error: BaseException) -> RateLimit:
    """What a rate-limit error says. Fields are False/None when it does not say."""
    cause = error if isinstance(error, ClientError) else error.__cause__
    body = cause.details if isinstance(cause, ClientError) else None
    inner = body.get("error") if isinstance(body, dict) else None
    details = inner.get("details") if isinstance(inner, dict) else None

    daily, wait = False, None
    for item in details if isinstance(details, list) else []:
        if not isinstance(item, dict):
            continue
        for violation in item.get("violations") or []:
            daily = daily or "PerDay" in str(violation.get("quotaId", ""))
        if match := _DELAY.match(str(item.get("retryDelay", ""))):
            wait = math.ceil(float(match[1]))
    return RateLimit(daily=daily, wait=wait)
