"""The custom MCP server — the showpiece of this repository.

The Model Context Protocol (MCP) is an open standard that lets an LLM call
external tools through a uniform interface. A *server* exposes a set of typed
tools; a *client* (here, our agent, or Claude Desktop / the MCP Inspector)
discovers and calls them. This module defines ``crm-research``, a server that
exposes a mock CRM as seven tools so an agent can research an account, find the
right decision-maker, detect buying signals, and log an activity back.

Design note: every tool is a thin async wrapper over :class:`CRMRepository`.
The repository holds *all* the logic, so the standalone stdio server and the
agent's in-process path run the exact same code. Tools return pydantic models
(FastMCP serializes them) and raise typed errors that surface as proper MCP
tool errors the agent can recover from.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from sales_research_agent.config import load_settings
from sales_research_agent.logging import configure_logging, get_logger
from sales_research_agent.mcp_server.crm import CRMRepository
from sales_research_agent.mcp_server.db import Database
from sales_research_agent.mcp_server.errors import CRMError
from sales_research_agent.mcp_server.seed import seed_database
from sales_research_agent.models import (
    Account,
    AccountSummary,
    ActivityRecord,
    ActivityType,
    Contact,
    Industry,
    Opportunity,
    Seniority,
    Signal,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable
    from typing import TypeVar

    _T = TypeVar("_T")

SERVER_NAME = "crm-research"


def build_server(repo: CRMRepository) -> FastMCP:
    """Construct a FastMCP server whose tools are bound to a repository.

    Args:
        repo: The CRM repository the tools delegate to.

    Returns:
        A configured :class:`FastMCP` instance ready to ``run()``.
    """
    mcp: FastMCP = FastMCP(
        SERVER_NAME,
        instructions=(
            "Tools for researching B2B accounts in a CRM: search accounts, read "
            "firmographics, list contacts by seniority, inspect open opportunities, "
            "detect recent buying signals, and log a research/outreach activity. "
            "Only state facts returned by these tools — never invent accounts, "
            "contacts, or signals."
        ),
    )

    async def _guard(coro: Awaitable[_T]) -> _T:
        """Run a repository coroutine, mapping CRM errors to MCP tool errors."""
        try:
            return await coro
        except CRMError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool
    async def search_accounts(
        query: str,
        industry: Industry | None = None,
        min_employees: int | None = None,
        max_employees: int | None = None,
    ) -> list[AccountSummary]:
        """Search the CRM for accounts matching a query and firmographic filters.

        Use this first when you only have a company name or an ideal-customer
        description. Matches the query against account name and description.

        Args:
            query: Free text, e.g. a company name or "warehouse automation".
            industry: Optional industry to restrict to.
            min_employees: Optional minimum headcount.
            max_employees: Optional maximum headcount.

        Returns:
            Lightweight account summaries (id, name, industry, size, HQ).
        """
        return await _guard(repo.search_accounts(query, industry, min_employees, max_employees))

    @mcp.tool
    async def get_account(account_id: str) -> Account:
        """Fetch full firmographics for a single account by id.

        Args:
            account_id: The account id, e.g. from ``search_accounts``.

        Returns:
            The complete account record.
        """
        return await _guard(repo.get_account(account_id))

    @mcp.tool
    async def list_contacts(account_id: str, seniority: Seniority | None = None) -> list[Contact]:
        """List the known contacts at an account, optionally by seniority.

        Use this to identify the right decision-maker (filter to VP / C-Level).

        Args:
            account_id: The account whose contacts to list.
            seniority: Optional seniority filter (IC, Manager, Director, VP, C-Level).

        Returns:
            The matching contacts.
        """
        return await _guard(repo.list_contacts(account_id, seniority))

    @mcp.tool
    async def get_contact(contact_id: str) -> Contact:
        """Fetch a single contact by id.

        Args:
            contact_id: The contact id.

        Returns:
            The contact record.
        """
        return await _guard(repo.get_contact(contact_id))

    @mcp.tool
    async def get_open_opportunities(account_id: str) -> list[Opportunity]:
        """List the open (in-flight) opportunities at an account.

        Args:
            account_id: The account whose opportunities to list.

        Returns:
            Opportunities not yet closed-won or closed-lost.
        """
        return await _guard(repo.get_open_opportunities(account_id))

    @mcp.tool
    async def get_account_signals(account_id: str, since_days: int = 90) -> list[Signal]:
        """Detect recent buying / intent signals for an account.

        Signals include funding rounds, executive hires, hiring surges,
        tech-stack changes, and expansion — the hooks for personalized outreach.

        Args:
            account_id: The account whose signals to fetch.
            since_days: Recency window in days (default 90).

        Returns:
            Matching signals, most recent first.
        """
        return await _guard(repo.get_account_signals(account_id, since_days))

    @mcp.tool
    async def log_activity(
        account_id: str, summary: str, activity_type: ActivityType
    ) -> ActivityRecord:
        """Record a research/outreach activity back to the CRM (write tool).

        Call this once you have produced a brief or outreach draft so the work
        is captured in the CRM — this is how the agent takes action, not just reads.

        Args:
            account_id: The account the activity relates to.
            summary: A concise description of what was done.
            activity_type: One of research, outreach, call, note.

        Returns:
            The persisted activity record (with id and timestamp).
        """
        return await _guard(repo.log_activity(account_id, summary, activity_type))

    return mcp


def build_default_server() -> FastMCP:
    """Build a server backed by the file-backed CRM, seeding it if empty.

    Returns:
        A server ready to run over stdio.
    """
    settings = load_settings()
    configure_logging(settings)
    log = get_logger(__name__)

    db = Database.connect(settings.crm_db_path)
    db.create_schema()
    # Seed on first launch so `serve-mcp` works without a manual seed step.
    count = db.connection.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
    if count == 0:
        stats = seed_database(db)
        log.info("crm.seeded", **stats)

    repo = CRMRepository(db)
    return build_server(repo)


def main() -> None:
    """Entry point for ``serve-mcp``: run the server over stdio."""
    server = build_default_server()
    server.run()  # stdio transport by default


if __name__ == "__main__":
    main()
