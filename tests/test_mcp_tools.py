"""Tests that drive the custom MCP server through an in-memory client.

These assert the server exposes the expected tools, returns structured data, and
surfaces CRM errors as proper MCP tool errors the agent can recover from.
"""

from __future__ import annotations

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from sales_research_agent.mcp_server.crm import CRMRepository
from sales_research_agent.mcp_server.server import build_server

pytestmark = pytest.mark.asyncio


async def test_server_exposes_all_seven_tools(repo: CRMRepository) -> None:
    server = build_server(repo)
    async with Client(server) as client:
        tools = await client.list_tools()
    names = {t.name for t in tools}
    assert names == {
        "search_accounts",
        "get_account",
        "list_contacts",
        "get_contact",
        "get_open_opportunities",
        "get_account_signals",
        "log_activity",
    }


async def test_get_account_returns_structured_data(repo: CRMRepository) -> None:
    server = build_server(repo)
    async with Client(server) as client:
        result = await client.call_tool("get_account", {"account_id": "acme-robotics"})
    assert result.data.name == "Acme Robotics"


async def test_search_accounts_returns_list(repo: CRMRepository) -> None:
    server = build_server(repo)
    async with Client(server) as client:
        result = await client.call_tool("search_accounts", {"query": "logistics"})
    assert isinstance(result.data, list)
    assert any(item.account_id == "northwind-logistics" for item in result.data)


async def test_missing_account_raises_tool_error(repo: CRMRepository) -> None:
    server = build_server(repo)
    async with Client(server) as client:
        with pytest.raises(ToolError) as exc:
            await client.call_tool("get_account", {"account_id": "ghost"})
    assert "ghost" in str(exc.value)


async def test_log_activity_write_tool(repo: CRMRepository) -> None:
    server = build_server(repo)
    async with Client(server) as client:
        result = await client.call_tool(
            "log_activity",
            {
                "account_id": "acme-robotics",
                "summary": "Researched account",
                "activity_type": "research",
            },
        )
    assert result.data.activity_id.startswith("act-")
