"""Tests for the provider implementations using injected fake SDK clients.

No network: each provider is given a fake client that records the request and
returns a canned response, so we verify both the request translation and the
response parsing.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from sales_research_agent.config import LLMProviderName, Settings
from sales_research_agent.providers import build_provider
from sales_research_agent.providers.anthropic_provider import AnthropicProvider
from sales_research_agent.providers.base import (
    Message,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)
from sales_research_agent.providers.openai_provider import OpenAIProvider

_TOOLS = [
    ToolSpec(
        name="get_account",
        description="Fetch an account.",
        input_schema={"type": "object", "properties": {"account_id": {"type": "string"}}},
    )
]


def _conversation() -> list[Message]:
    """A conversation exercising every block type for translation coverage."""
    return [
        Message.user_text("Research Acme."),
        Message(
            role="assistant",
            blocks=[
                TextBlock(text="Looking it up."),
                ToolUseBlock(id="tc1", name="get_account", input={"account_id": "acme"}),
            ],
        ),
        Message(
            role="user",
            blocks=[ToolResultBlock(tool_call_id="tc1", content="{}", is_error=False)],
        ),
    ]


# --- Anthropic ----------------------------------------------------------------


class _FakeAnthropic:
    def __init__(self) -> None:
        self.captured: dict[str, Any] = {}
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs: Any) -> Any:
        self.captured = kwargs
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="Here is the account."),
                SimpleNamespace(
                    type="tool_use", id="tc2", name="get_account", input={"account_id": "acme"}
                ),
            ],
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
        )


async def test_anthropic_translates_and_parses() -> None:
    client = _FakeAnthropic()
    provider = AnthropicProvider(Settings(anthropic_api_key="k"), client=client)

    result = await provider.run_turn("system", _conversation(), _TOOLS)

    assert result.text == "Here is the account."
    assert result.tool_calls[0].name == "get_account"
    assert result.tool_calls[0].arguments == {"account_id": "acme"}
    assert result.usage.input_tokens == 11
    # Request translation: tools and tool_result block were mapped.
    assert client.captured["tools"][0]["name"] == "get_account"
    last = client.captured["messages"][-1]["content"][0]
    assert last["type"] == "tool_result"
    assert last["tool_use_id"] == "tc1"


# --- OpenAI -------------------------------------------------------------------


class _FakeOpenAI:
    def __init__(self) -> None:
        self.captured: dict[str, Any] = {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.captured = kwargs
        tool_call = SimpleNamespace(
            id="tc9",
            function=SimpleNamespace(name="get_account", arguments='{"account_id": "acme"}'),
        )
        message = SimpleNamespace(content="On it.", tool_calls=[tool_call])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(prompt_tokens=13, completion_tokens=4),
        )


async def test_openai_translates_and_parses() -> None:
    client = _FakeOpenAI()
    provider = OpenAIProvider(Settings(openai_api_key="k"), client=client)

    result = await provider.run_turn("system", _conversation(), _TOOLS)

    assert result.text == "On it."
    assert result.tool_calls[0].arguments == {"account_id": "acme"}
    assert result.usage.input_tokens == 13
    assert result.usage.output_tokens == 4
    # Request translation: tool_result became a role:tool message.
    roles = [m["role"] for m in client.captured["messages"]]
    assert roles[0] == "system"
    assert "tool" in roles
    assert client.captured["tools"][0]["function"]["name"] == "get_account"


# --- factory + key handling ---------------------------------------------------


def test_build_provider_selects_anthropic() -> None:
    settings = Settings(llm_provider=LLMProviderName.ANTHROPIC, anthropic_api_key="k")
    assert build_provider(settings).name == "anthropic"


def test_build_provider_selects_openai() -> None:
    settings = Settings(llm_provider=LLMProviderName.OPENAI, openai_api_key="k")
    assert build_provider(settings).name == "openai"


def test_require_keys_raise_when_missing() -> None:
    settings = Settings()
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        settings.require_anthropic_key()
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        settings.require_openai_key()


def test_require_keys_return_when_present() -> None:
    settings = Settings(anthropic_api_key="a", openai_api_key="o")
    assert settings.require_anthropic_key() == "a"
    assert settings.require_openai_key() == "o"
