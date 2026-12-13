"""The provider-agnostic research agent.

- :mod:`sales_research_agent.agent.core` — the tool-use loop (``ResearchAgent``).
- :mod:`sales_research_agent.agent.tools` — in-process binding of the CRM tools
  plus the terminal ``submit_research_brief`` tool, with provenance tracking.
- :mod:`sales_research_agent.agent.prompts` — the versioned system prompt.
"""

from __future__ import annotations

from sales_research_agent.agent.core import AgentResult, ResearchAgent

__all__ = ["AgentResult", "ResearchAgent"]
