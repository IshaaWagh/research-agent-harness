"""Loads and validates settings from environment variables and .env."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from questbunny_harness.budget import Limits

# The agent's tool restrictions are registered for this provider only.
PROVIDER = "google_genai"
DEFAULT_MODEL = f"{PROVIDER}:gemini-3.6-flash"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class ConfigError(Exception):
    """A setting is missing or invalid. The message is safe to show the user."""


@dataclass(frozen=True)
class Settings:
    """Validated settings.

    The API key is deliberately not stored here, so it cannot be printed by
    accident. The Gemini library reads it from the environment itself.
    """

    model: str
    limits: Limits = Limits()


def load_settings() -> Settings:
    """Read settings, or raise ConfigError explaining what to fix.

    Variables already set in the terminal take priority over .env.
    """
    load_dotenv(ENV_FILE)

    model = os.environ.get("QUESTBUNNY_MODEL", "").strip() or DEFAULT_MODEL
    provider, _, model_name = model.partition(":")
    if provider != PROVIDER or not model_name.strip():
        raise ConfigError(
            f"QUESTBUNNY_MODEL is {model!r}, but it must look like "
            f"'{DEFAULT_MODEL}'. Only Gemini models are supported for now."
        )

    if not os.environ.get("GOOGLE_API_KEY", "").strip():
        raise ConfigError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your "
            "Gemini API key from https://aistudio.google.com/api-keys"
        )

    return Settings(model=model, limits=_load_limits())


# env variable -> (Limits field, type)
LIMIT_VARIABLES = {
    "QUESTBUNNY_MAX_SEARCHES": ("max_searches", int),
    "QUESTBUNNY_MAX_READS": ("max_reads", int),
    "QUESTBUNNY_MAX_MODEL_CALLS": ("max_model_calls", int),
    "QUESTBUNNY_MAX_SECONDS": ("max_seconds", float),
    "QUESTBUNNY_MAX_SOURCES": ("max_sources", int),
    "QUESTBUNNY_MAX_TOKENS": ("max_tokens", int),
}


def _load_limits() -> Limits:
    """Limits from optional QUESTBUNNY_MAX_* variables; unset ones keep their defaults."""
    values = {}
    for variable, (field, kind) in LIMIT_VARIABLES.items():
        raw = os.environ.get(variable, "").strip()
        if not raw:
            continue
        try:
            values[field] = kind(raw)
        except ValueError:
            raise ConfigError(f"{variable} is {raw!r}, but it must be a number.") from None
    try:
        return Limits(**values)
    except ValueError as error:
        raise ConfigError(f"Invalid limits: {error}") from None
