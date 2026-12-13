"""OpenAI implementation of :class:`LLMProvider`.

This mirrors :mod:`anthropic_provider` behind the same contract, so switching
``LLM_PROVIDER=openai`` requires no change anywhere else in the codebase.

Design note: the build spec suggested the OpenAI Agents SDK (``Agent`` +
``Runner``). ``Runner`` owns its *own* tool-use loop, whereas our
:class:`LLMProvider` contract is deliberately single-turn — the provider-agnostic
loop lives in :mod:`sales_research_agent.agent.core` and must be identical across
providers. Nesting ``Runner`` inside our loop would duplicate the control flow
and split the guardrail logic. So we implement the same single-turn contract
directly on the OpenAI Chat Completions tool-calling API. This is the only module
that imports the ``openai`` SDK.
"""

from __future__ import annotations

import json
from typing import Any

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


class OpenAIProvider:
    """Runs tool-use turns against the OpenAI Chat Completions API."""

    name = "openai"

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        """Construct the provider.

        Args:
            settings: Application settings (model + key).
            client: Optional pre-built async client (injected in tests).
        """
        self._model = settings.openai_model
        if client is not None:
            self._client = client
        else:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=settings.require_openai_key())

    async def run_turn(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> TurnResult:
        """Run one OpenAI turn.

        Args:
            system: The system prompt.
            messages: The neutral conversation so far.
            tools: The tools the model may call.

        Returns:
            The turn result with text, tool calls, and token usage.
        """
        payload: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for message in messages:
            payload.extend(_to_openai_messages(message))

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=payload,
            tools=[_to_openai_tool(t) for t in tools],
            tool_choice="auto",
        )

        choice = response.choices[0].message
        tool_calls: list[ToolCall] = []
        for tc in choice.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=_parse_args(tc.function.arguments),
                )
            )

        usage = response.usage
        return TurnResult(
            text=choice.content,
            tool_calls=tool_calls,
            usage=Usage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
        )


def _parse_args(raw: str | None) -> dict[str, Any]:
    """Parse a JSON tool-argument string, tolerating empties."""
    if not raw:
        return {}
    parsed: dict[str, Any] = json.loads(raw)
    return parsed


def _to_openai_tool(spec: ToolSpec) -> dict[str, Any]:
    """Translate a neutral tool spec to the OpenAI function-tool format."""
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.input_schema,
        },
    }


def _to_openai_messages(message: Message) -> list[dict[str, Any]]:
    """Translate one neutral message into one or more OpenAI messages.

    Tool results become separate ``role: tool`` messages, as the Chat
    Completions API requires.
    """
    if message.role == "assistant":
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in message.blocks:
            if isinstance(block, TextBlock):
                text_parts.append(block.text)
            elif isinstance(block, ToolUseBlock):
                tool_calls.append(
                    {
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.input),
                        },
                    }
                )
        assistant: dict[str, Any] = {"role": "assistant"}
        assistant["content"] = "\n".join(text_parts) if text_parts else None
        if tool_calls:
            assistant["tool_calls"] = tool_calls
        return [assistant]

    # user role: split text blocks and tool_result blocks
    out: list[dict[str, Any]] = []
    text_parts = []
    for block in message.blocks:
        if isinstance(block, TextBlock):
            text_parts.append(block.text)
        elif isinstance(block, ToolResultBlock):
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": block.tool_call_id,
                    "content": block.content,
                }
            )
    if text_parts:
        out.append({"role": "user", "content": "\n".join(text_parts)})
    return out
