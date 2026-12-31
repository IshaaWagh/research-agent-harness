"""Tests for settings. The keys used here are made up."""

import pytest

from questbunny_harness import config
from questbunny_harness.config import DEFAULT_MODEL, ConfigError, load_settings


def test_default_model_is_used(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    assert load_settings().model == DEFAULT_MODEL


def test_settings_are_read_from_env_file():
    config.ENV_FILE.write_text(
        "GOOGLE_API_KEY=fake-key\nQUESTBUNNY_MODEL=google_genai:some-model\n", encoding="utf-8"
    )
    assert load_settings().model == "google_genai:some-model"


def test_terminal_variables_take_priority_over_env_file(monkeypatch):
    config.ENV_FILE.write_text("QUESTBUNNY_MODEL=google_genai:from-file\n", encoding="utf-8")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setenv("QUESTBUNNY_MODEL", "google_genai:from-terminal")
    assert load_settings().model == "google_genai:from-terminal"


@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_or_blank_key_is_explained(monkeypatch, key):
    if key is not None:
        monkeypatch.setenv("GOOGLE_API_KEY", key)
    with pytest.raises(ConfigError, match="GOOGLE_API_KEY is not set.*env.example"):
        load_settings()


@pytest.mark.parametrize(
    "model", ["openai:gpt-6-luna", "gemini-4-hydrogen", "google_genai:", "google_genai: "]
)
def test_unsupported_model_is_rejected(monkeypatch, model):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setenv("QUESTBUNNY_MODEL", model)
    with pytest.raises(ConfigError, match="QUESTBUNNY_MODEL"):
        load_settings()


def test_settings_never_contain_the_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    assert "fake-key" not in repr(load_settings())


def test_limits_default_and_can_be_overridden(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    assert load_settings().limits.max_searches == 8
    monkeypatch.setenv("QUESTBUNNY_MAX_SEARCHES", "12")
    monkeypatch.setenv("QUESTBUNNY_MAX_SECONDS", "900")
    monkeypatch.setenv("QUESTBUNNY_MAX_TOKENS", "50000")
    limits = load_settings().limits
    assert (limits.max_searches, limits.max_seconds, limits.max_tokens) == (12, 900.0, 50000)
    assert limits.max_reads == 6


@pytest.mark.parametrize(
    "variable, value",
    [
        ("QUESTBUNNY_MAX_SEARCHES", "many"),
        ("QUESTBUNNY_MAX_READS", "0"),
        ("QUESTBUNNY_MAX_MODEL_CALLS", "2"),
        ("QUESTBUNNY_MAX_SECONDS", "60"),
    ],
)
def test_bad_limits_are_explained(monkeypatch, variable, value):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    monkeypatch.setenv(variable, value)
    with pytest.raises(ConfigError, match="QUESTBUNNY_MAX|limits"):
        load_settings()
