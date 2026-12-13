"""Provider-agnostic LLM contract.

The agent reasons in terms of these neutral types only. Each concrete provider
translates them to/from its native SDK format:

- :class:`ToolSpec` — a tool the model may call (name, description, JSON schema).
- :class:`ToolCall` — the model's request to call a tool.
- :class:`Message` — one turn of the conversation, made of typed content blocks.
- :class:`TurnResult` — what one model turn produced (text + tool calls + usage).

The block model mirrors a tool-use conversation: assistant turns carry text and
``tool_use`` blocks; the following user turn carries ``tool_result`` blocks.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class ToolSpec(BaseModel):
    """A tool advertised to the model."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    input_schema: dict[str, Any] = Field(description="JSON Schema for the tool arguments.")


class ToolCall(BaseModel):
    """A model's request to invoke a tool."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class TextBlock(BaseModel):
    """A plain-text content block."""

    type: Literal["text"] = "text"
    text: str


class ToolUseBlock(BaseModel):
    """An assistant block requesting a tool call."""

    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any] = Field(default_factory=dict)


class ToolResultBlock(BaseModel):
    """A user block returning the result of a tool call."""

    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    content: str
    is_error: bool = False


ContentBlock = TextBlock | ToolUseBlock | ToolResultBlock


class Message(BaseModel):
    """One conversation turn from the user or the assistant."""

    role: Literal["user", "assistant"]
    blocks: list[ContentBlock]

    @classmethod
    def user_text(cls, text: str) -> Message:
        """Build a user message containing a single text block.

        Args:
            text: The user text.

        Returns:
            The constructed message.
        """
        return cls(role="user", blocks=[TextBlock(text=text)])


class Usage(BaseModel):
    """Token accounting for one or more turns."""

    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        """Sum two usage records.

        Args:
            other: The usage to add.

        Returns:
            The combined usage.
        """
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class TurnResult(BaseModel):
    """The outcome of a single model turn."""

    text: str | None = Field(default=None, description="Any free-text the model emitted.")
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)

    @property
    def wants_tools(self) -> bool:
        """Whether the model requested at least one tool call.

        Returns:
            ``True`` if there are tool calls to execute.
        """
        return bool(self.tool_calls)

    def assistant_message(self) -> Message:
        """Reconstruct the assistant message for this turn.

        Combines any text and tool-use blocks so the conversation can be replayed
        back to the provider on the next turn.

        Returns:
            The assistant message representing this turn.
        """
        blocks: list[ContentBlock] = []
        if self.text:
            blocks.append(TextBlock(text=self.text))
        for call in self.tool_calls:
            blocks.append(ToolUseBlock(id=call.id, name=call.name, input=call.arguments))
        return Message(role="assistant", blocks=blocks)


@runtime_checkable
class LLMProvider(Protocol):
    """The single contract the agent depends on.

    Implementations must be stateless with respect to the conversation: the
    agent owns the transcript and passes it in full each turn.
    """

    name: str

    async def run_turn(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> TurnResult:
        """Run one model turn.

        Args:
            system: The system prompt.
            messages: The full conversation so far.
            tools: The tools the model may call.

        Returns:
            The turn result (text and/or tool calls, plus usage).
        """
        ...
