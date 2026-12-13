"""In-process binding of the CRM tools for the agent.

This is the agent's view of the MCP toolset. Rather than spawn the stdio server,
the agent drives the same :class:`CRMRepository` directly (the spec's in-process
path) — so evals and tests run without a subprocess while sharing one code path.

The :class:`Toolbox` also records the provenance of every entity the tools
return (account / contact / signal ids). The guardrail in ``core.py`` uses that
record to prove the final brief only references data that came from a tool.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from sales_research_agent.mcp_server.crm import CRMRepository
from sales_research_agent.mcp_server.errors import CRMError
from sales_research_agent.models import (
    Account,
    AccountSummary,
    ActivityType,
    Contact,
    Industry,
    ResearchBrief,
    Seniority,
    Signal,
)
from sales_research_agent.providers.base import ToolCall, ToolSpec

SUBMIT_TOOL_NAME = "submit_research_brief"

_Handler = Callable[[dict[str, Any]], Awaitable[Any]]


@dataclass(frozen=True)
class _Tool:
    """An internal tool definition: its spec plus its async handler."""

    spec: ToolSpec
    handler: _Handler


@dataclass
class Provenance:
    """The set of entity ids that have appeared in tool results so far."""

    account_ids: set[str] = field(default_factory=set)
    contact_ids: set[str] = field(default_factory=set)
    signal_ids: set[str] = field(default_factory=set)

    def record(self, value: Any) -> None:
        """Record ids from a tool result (model, list of models, or summary).

        Args:
            value: A returned pydantic model or list thereof.
        """
        items = value if isinstance(value, list) else [value]
        for item in items:
            if isinstance(item, Account | AccountSummary):
                self.account_ids.add(item.account_id)
            elif isinstance(item, Contact):
                self.contact_ids.add(item.contact_id)
                self.account_ids.add(item.account_id)
            elif isinstance(item, Signal):
                self.signal_ids.add(item.signal_id)
                self.account_ids.add(item.account_id)


def _dump(value: Any) -> str:
    """Serialize a tool result (model or list of models) to JSON text.

    Args:
        value: The handler return value.

    Returns:
        A JSON string for the provider's tool_result content.
    """
    if isinstance(value, list):
        return json.dumps([m.model_dump(mode="json") for m in value], indent=2)
    if isinstance(value, BaseModel):
        return value.model_dump_json(indent=2)
    return json.dumps(value)


class Toolbox:
    """Builds tool specs and dispatches tool calls to the CRM repository."""

    def __init__(self, repo: CRMRepository) -> None:
        """Inject the repository the tools operate on.

        Args:
            repo: The CRM repository.
        """
        self._repo = repo
        self.provenance = Provenance()
        self._tools: dict[str, _Tool] = self._build_tools()

    def specs(self) -> list[ToolSpec]:
        """Return the specs for every tool advertised to the model.

        Returns:
            All tool specs, including the terminal submit tool.
        """
        return [t.spec for t in self._tools.values()]

    async def dispatch(self, call: ToolCall) -> tuple[str, bool]:
        """Execute a tool call and return its serialized result.

        Args:
            call: The model's tool call.

        Returns:
            A ``(content, is_error)`` tuple for a ``tool_result`` block.
        """
        tool = self._tools.get(call.name)
        if tool is None:
            return (f"Unknown tool {call.name!r}.", True)
        try:
            result = await tool.handler(call.arguments)
        except CRMError as exc:
            return (str(exc), True)
        except (ValueError, KeyError, TypeError) as exc:
            return (f"Invalid arguments for {call.name}: {exc}", True)
        self.provenance.record(result)
        return (_dump(result), False)

    # --- tool construction -----------------------------------------------------

    def _build_tools(self) -> dict[str, _Tool]:
        repo = self._repo

        async def search_accounts(a: dict[str, Any]) -> list[AccountSummary]:
            industry = Industry(a["industry"]) if a.get("industry") else None
            return await repo.search_accounts(
                query=a["query"],
                industry=industry,
                min_employees=a.get("min_employees"),
                max_employees=a.get("max_employees"),
            )

        async def get_account(a: dict[str, Any]) -> Account:
            return await repo.get_account(a["account_id"])

        async def list_contacts(a: dict[str, Any]) -> list[Contact]:
            seniority = Seniority(a["seniority"]) if a.get("seniority") else None
            return await repo.list_contacts(a["account_id"], seniority)

        async def get_contact(a: dict[str, Any]) -> Contact:
            return await repo.get_contact(a["contact_id"])

        async def get_open_opportunities(a: dict[str, Any]) -> list[Any]:
            return await repo.get_open_opportunities(a["account_id"])

        async def get_account_signals(a: dict[str, Any]) -> list[Signal]:
            return await repo.get_account_signals(a["account_id"], int(a.get("since_days", 90)))

        async def log_activity(a: dict[str, Any]) -> Any:
            return await repo.log_activity(
                a["account_id"], a["summary"], ActivityType(a["activity_type"])
            )

        tools = [
            _Tool(
                ToolSpec(
                    name="search_accounts",
                    description=(
                        "Search the CRM for accounts by free-text query with optional "
                        "industry and headcount filters. Use this first when you only "
                        "have a company name or an ICP description."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "industry": {
                                "type": "string",
                                "enum": [i.value for i in Industry],
                            },
                            "min_employees": {"type": "integer", "minimum": 1},
                            "max_employees": {"type": "integer", "minimum": 1},
                        },
                        "required": ["query"],
                    },
                ),
                search_accounts,
            ),
            _Tool(
                ToolSpec(
                    name="get_account",
                    description="Fetch full firmographics for one account by id.",
                    input_schema={
                        "type": "object",
                        "properties": {"account_id": {"type": "string"}},
                        "required": ["account_id"],
                    },
                ),
                get_account,
            ),
            _Tool(
                ToolSpec(
                    name="list_contacts",
                    description=(
                        "List contacts at an account, optionally filtered by seniority. "
                        "Use to find the right decision-maker (filter to VP / C-Level)."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "account_id": {"type": "string"},
                            "seniority": {
                                "type": "string",
                                "enum": [s.value for s in Seniority],
                            },
                        },
                        "required": ["account_id"],
                    },
                ),
                list_contacts,
            ),
            _Tool(
                ToolSpec(
                    name="get_contact",
                    description="Fetch a single contact by id.",
                    input_schema={
                        "type": "object",
                        "properties": {"contact_id": {"type": "string"}},
                        "required": ["contact_id"],
                    },
                ),
                get_contact,
            ),
            _Tool(
                ToolSpec(
                    name="get_open_opportunities",
                    description="List the open opportunities at an account.",
                    input_schema={
                        "type": "object",
                        "properties": {"account_id": {"type": "string"}},
                        "required": ["account_id"],
                    },
                ),
                get_open_opportunities,
            ),
            _Tool(
                ToolSpec(
                    name="get_account_signals",
                    description=(
                        "Detect recent buying/intent signals (funding, exec hires, "
                        "hiring surges, tech adoption, expansion) for an account."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "account_id": {"type": "string"},
                            "since_days": {"type": "integer", "minimum": 1, "default": 90},
                        },
                        "required": ["account_id"],
                    },
                ),
                get_account_signals,
            ),
            _Tool(
                ToolSpec(
                    name="log_activity",
                    description=(
                        "Record a research/outreach activity back to the CRM. Call this "
                        "once you have produced the brief so the work is captured."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "account_id": {"type": "string"},
                            "summary": {"type": "string"},
                            "activity_type": {
                                "type": "string",
                                "enum": [t.value for t in ActivityType],
                            },
                        },
                        "required": ["account_id", "summary", "activity_type"],
                    },
                ),
                log_activity,
            ),
            _Tool(
                ToolSpec(
                    name=SUBMIT_TOOL_NAME,
                    description=(
                        "Submit the final structured research brief. Call this exactly "
                        "once when research is complete. Every account/contact/signal id "
                        "you reference must have come from a previous tool result."
                    ),
                    input_schema=_research_brief_schema(),
                ),
                _submit_not_callable,
            ),
        ]
        return {t.spec.name: t for t in tools}


async def _submit_not_callable(_: dict[str, Any]) -> Any:
    """Placeholder handler: the submit tool is intercepted by the agent core."""
    raise RuntimeError("submit_research_brief is handled by the agent loop, not dispatched.")


def _research_brief_schema() -> dict[str, Any]:
    """Return the JSON schema for the submit tool's arguments.

    Returns:
        The JSON Schema derived from :class:`ResearchBrief`.
    """
    schema = ResearchBrief.model_json_schema()
    schema.pop("title", None)
    return schema
