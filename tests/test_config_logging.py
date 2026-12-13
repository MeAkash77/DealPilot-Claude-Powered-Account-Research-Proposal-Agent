"""Tests for configuration loading and logging setup."""

from __future__ import annotations

import pytest

from sales_research_agent import logging as log_mod
from sales_research_agent.config import LLMProviderName, LogFormat, Settings, load_settings


def test_load_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    settings = load_settings()
    assert settings.llm_provider is LLMProviderName.ANTHROPIC
    assert settings.agent_max_iterations >= 1


def test_settings_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("AGENT_MAX_ITERATIONS", "9")
    settings = Settings()
    assert settings.llm_provider is LLMProviderName.OPENAI
    assert settings.agent_max_iterations == 9


@pytest.mark.parametrize("fmt", [LogFormat.PRETTY, LogFormat.JSON])
def test_configure_logging(fmt: LogFormat, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(log_mod, "_configured", False)
    log_mod.configure_logging(Settings(log_format=fmt, log_level="debug"))
    logger = log_mod.get_logger("test")
    logger.info("hello", key="value")  # should not raise


def test_configure_logging_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(log_mod, "_configured", True)
    # Should early-return without reconfiguring.
    log_mod.configure_logging(Settings())
