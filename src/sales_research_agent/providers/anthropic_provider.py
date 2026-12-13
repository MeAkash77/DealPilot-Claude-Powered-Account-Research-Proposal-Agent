"""Anthropic (Claude) implementation of :class:`LLMProvider`.

Translates the neutral block model to/from the Claude Messages API tool-use
format. This is the only module that imports the ``anthropic`` SDK.
"""

from __future__ import annotations

from typing import Any, cast

from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolParam

from sales_research_agent.config import Settings
from sales_research_agent.providers.base import (
    Message,
    TextBlock,
    ToolCall,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    TurnResult,
    Usage,
)

_MAX_TOKENS = 4096


class AnthropicProvider:
    """Runs tool-use turns against the Claude Messages API."""

    name = "anthropic"

    def __init__(self, settings: Settings, client: AsyncAnthropic | None = None) -> None:
        """Construct the provider.

        Args:
            settings: Application settings (model + key).
            client: Optional pre-built async client (injected in tests).
        """
        self._model = settings.anthropic_model
        self._client = client or AsyncAnthropic(api_key=settings.require_anthropic_key())

    async def run_turn(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> TurnResult:
        """Run one Claude turn.

        Args:
            system: The system prompt.
            messages: The neutral conversation so far.
            tools: The tools the model may call.

        Returns:
            The turn result with text, tool calls, and token usage.
        """
        response = await self._client.messages.create(
            model=self._model,
            max_tokens=_MAX_TOKENS,
            system=system,
            messages=[_to_anthropic_message(m) for m in messages],
            tools=[_to_anthropic_tool(t) for t in tools],
        )

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=dict(block.input) if isinstance(block.input, dict) else {},
                    )
                )

        return TurnResult(
            text="\n".join(text_parts) if text_parts else None,
            tool_calls=tool_calls,
            usage=Usage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            ),
        )


def _to_anthropic_tool(spec: ToolSpec) -> ToolParam:
    """Translate a neutral tool spec to the Anthropic tool format."""
    return {
        "name": spec.name,
        "description": spec.description,
        "input_schema": spec.input_schema,
    }


def _to_anthropic_message(message: Message) -> MessageParam:
    """Translate a neutral message to an Anthropic message param."""
    content: list[dict[str, Any]] = []
    for block in message.blocks:
        if isinstance(block, TextBlock):
            content.append({"type": "text", "text": block.text})
        elif isinstance(block, ToolUseBlock):
            content.append(
                {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
            )
        elif isinstance(block, ToolResultBlock):
            content.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.tool_call_id,
                    "content": block.content,
                    "is_error": block.is_error,
                }
            )
    return cast(MessageParam, {"role": message.role, "content": content})
