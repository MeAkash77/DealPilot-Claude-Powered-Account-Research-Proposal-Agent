"""Application configuration.

All configuration is 12-factor: values come from environment variables or a
local ``.env`` file, never from magic constants scattered across the code.
:class:`Settings` is the single source of truth and is injected wherever
configuration is needed.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProviderName(StrEnum):
    """Selects which LLM backend the agent runs against."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"


class LogFormat(StrEnum):
    """Controls structlog rendering."""

    PRETTY = "pretty"
    JSON = "json"


class Settings(BaseSettings):
    """Strongly-typed application settings loaded from env / ``.env``.

    Attributes:
        llm_provider: Which provider implementation the agent uses.
        anthropic_api_key: API key for the Claude Messages API.
        anthropic_model: Claude model id used for tool-use turns.
        openai_api_key: API key for the OpenAI Agents SDK mirror.
        openai_model: OpenAI model id used for the mirror.
        crm_db_path: Filesystem path to the file-backed CRM SQLite database.
        log_format: ``pretty`` for development, ``json`` for production.
        log_level: Standard logging level name.
        agent_max_iterations: Hard guard on the agent's tool-use loop.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_provider: LLMProviderName = LLMProviderName.ANTHROPIC

    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-opus-4-8"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1"

    crm_db_path: Path = Field(default=Path("data/crm.db"))

    log_format: LogFormat = LogFormat.PRETTY
    log_level: str = "info"

    agent_max_iterations: int = Field(default=12, ge=1, le=50)

    def require_anthropic_key(self) -> str:
        """Return the Anthropic key or raise a clear error if it is missing.

        Returns:
            The configured API key.

        Raises:
            RuntimeError: If no key is configured.
        """
        if not self.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return self.anthropic_api_key

    def require_openai_key(self) -> str:
        """Return the OpenAI key or raise a clear error if it is missing.

        Returns:
            The configured API key.

        Raises:
            RuntimeError: If no key is configured.
        """
        if not self.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return self.openai_api_key


def load_settings() -> Settings:
    """Build a :class:`Settings` instance from the environment.

    Returns:
        A fully-populated settings object.
    """
    return Settings()
