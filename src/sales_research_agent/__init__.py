"""Sales-research agent: a provider-agnostic Claude agent with a custom MCP server.

The package is layered so each concern is independently testable:

- :mod:`sales_research_agent.models` — shared pydantic data models.
- :mod:`sales_research_agent.mcp_server` — the custom MCP server and CRM data layer.
- :mod:`sales_research_agent.providers` — the ``LLMProvider`` protocol and its
  Anthropic / OpenAI implementations.
- :mod:`sales_research_agent.agent` — the provider-agnostic tool-use loop.
- :mod:`sales_research_agent.cli` — the Typer command-line entry point.
"""

__version__ = "1.0.0"
