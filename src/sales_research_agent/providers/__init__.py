"""LLM provider abstraction and concrete implementations.

The agent core depends only on :class:`~sales_research_agent.providers.base.LLMProvider`
— never on the ``anthropic`` or ``openai`` SDKs directly. Concrete providers are
selected at runtime by the ``LLM_PROVIDER`` setting via :func:`build_provider`.
"""

from __future__ import annotations

from sales_research_agent.config import LLMProviderName, Settings
from sales_research_agent.providers.base import (
    LLMProvider,
    Message,
    TextBlock,
    ToolCall,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    TurnResult,
    Usage,
)


def build_provider(settings: Settings) -> LLMProvider:
    """Construct the provider selected by settings.

    Args:
        settings: Application settings (``llm_provider`` chooses the backend).

    Returns:
        A ready-to-use provider implementing :class:`LLMProvider`.

    Raises:
        RuntimeError: If the selected provider's dependency or key is missing.
    """
    if settings.llm_provider is LLMProviderName.ANTHROPIC:
        from sales_research_agent.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(settings)

    from sales_research_agent.providers.openai_provider import OpenAIProvider

    return OpenAIProvider(settings)


__all__ = [
    "LLMProvider",
    "Message",
    "TextBlock",
    "ToolCall",
    "ToolResultBlock",
    "ToolSpec",
    "ToolUseBlock",
    "TurnResult",
    "Usage",
    "build_provider",
]
