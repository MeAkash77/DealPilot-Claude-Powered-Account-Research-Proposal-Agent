"""The custom MCP server and its CRM data-access layer.

Layering (each module depends only on the one below it):

- :mod:`sales_research_agent.mcp_server.server` — FastMCP bindings (the showpiece).
- :mod:`sales_research_agent.mcp_server.crm` — typed repository query methods.
- :mod:`sales_research_agent.mcp_server.db` — the SQLite connection + schema.
- :mod:`sales_research_agent.mcp_server.seed` — loads JSON fixtures into the DB.
"""
