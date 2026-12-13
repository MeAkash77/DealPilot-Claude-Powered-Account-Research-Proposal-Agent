"""Command-line interface (the presentation layer).

This is the only module allowed to print to stdout for human consumption — it
renders rich output for demos. Commands:

- ``seed``       — (re)seed the file-backed CRM from fixtures.
- ``serve-mcp``  — run the custom MCP server over stdio.
- ``research``   — run the agent against an account / ICP and render the brief.
"""

from __future__ import annotations

import asyncio

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from sales_research_agent.agent.core import AgentResult, ResearchAgent
from sales_research_agent.config import LLMProviderName, load_settings
from sales_research_agent.logging import configure_logging
from sales_research_agent.mcp_server.crm import CRMRepository
from sales_research_agent.mcp_server.db import Database
from sales_research_agent.mcp_server.seed import seed_database
from sales_research_agent.models import ResearchBrief
from sales_research_agent.providers import build_provider

app = typer.Typer(
    name="sales-research-agent",
    help="Sales-research agent with a custom MCP server over a mock CRM.",
    add_completion=False,
    no_args_is_help=True,
)


def _console() -> Console:
    """Build a fresh console bound to the current stdout.

    A fresh instance per command keeps output correct under test runners that
    swap ``sys.stdout`` between invocations.

    Returns:
        A new rich console.
    """
    return Console()


def _ensure_seeded(db: Database) -> None:
    """Create the schema and seed the DB if it is empty."""
    db.create_schema()
    count = db.connection.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
    if count == 0:
        seed_database(db)


@app.command()
def seed() -> None:
    """(Re)seed the file-backed CRM database from the JSON fixtures."""
    settings = load_settings()
    configure_logging(settings)
    console = _console()
    db = Database.connect(settings.crm_db_path)
    stats = seed_database(db)
    table = Table(title="Seeded CRM", show_header=True)
    table.add_column("Entity")
    table.add_column("Rows", justify="right")
    for name, n in stats.items():
        table.add_row(name, str(n))
    console.print(table)
    console.print(f"[green]Database ready at[/green] {settings.crm_db_path}")
    db.close()


@app.command("serve-mcp")
def serve_mcp() -> None:
    """Run the custom MCP server over stdio (for Inspector / Claude Desktop)."""
    from sales_research_agent.mcp_server.server import main as serve

    serve()


@app.command()
def research(
    goal: str = typer.Argument(..., help="Account name, account id, or ICP query."),
    provider: LLMProviderName | None = typer.Option(
        None, "--provider", "-p", help="Override LLM_PROVIDER for this run."
    ),
) -> None:
    """Research an account and print a structured brief + outreach draft."""
    settings = load_settings()
    if provider is not None:
        settings.llm_provider = provider
    configure_logging(settings)
    console = _console()

    db = Database.connect(settings.crm_db_path)
    _ensure_seeded(db)
    repo = CRMRepository(db)

    try:
        llm = build_provider(settings)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    agent = ResearchAgent(llm, repo, settings)
    with console.status(f"[bold]Researching[/bold] {goal!r} via {llm.name}…"):
        result = asyncio.run(agent.research(goal))

    _render_result(console, result)
    db.close()


def _render_result(console: Console, result: AgentResult) -> None:
    """Render an :class:`AgentResult` to the console."""
    _render_brief(console, result.brief)
    meta = Table.grid(padding=(0, 2))
    meta.add_row("Provider iterations", str(result.iterations))
    meta.add_row("Tool calls", ", ".join(result.tool_calls) or "—")
    meta.add_row(
        "Tokens",
        f"in {result.usage.input_tokens} / out {result.usage.output_tokens}",
    )
    meta.add_row("Prompt version", result.prompt_version)
    console.print(Panel(meta, title="Run telemetry", border_style="dim"))


def _render_brief(console: Console, brief: ResearchBrief) -> None:
    """Render a :class:`ResearchBrief` to the console."""
    name = brief.account.name if brief.account else "(account not found)"
    console.print(Panel(f"[bold]{name}[/bold]\n\n{brief.overview}", title="Research brief"))

    if brief.detected_signals:
        sig_table = Table(title="Detected signals", show_header=True, expand=True)
        sig_table.add_column("Type")
        sig_table.add_column("Headline")
        sig_table.add_column("Date", justify="right")
        for s in brief.detected_signals:
            sig_table.add_row(s.signal_type.value, s.headline, s.detected_on.isoformat())
        console.print(sig_table)

    if brief.target_contacts:
        c_table = Table(title="Target contacts", show_header=True, expand=True)
        c_table.add_column("Name")
        c_table.add_column("Title")
        c_table.add_column("Seniority")
        c_table.add_column("Why")
        for c in brief.target_contacts:
            c_table.add_row(c.name, c.title, c.seniority.value, c.rationale)
        console.print(c_table)

    console.print(
        Panel(
            f"Fit score: [bold]{brief.fit.score}/5[/bold]\n{brief.fit.summary}",
            title="Fit assessment",
            border_style="cyan",
        )
    )

    if brief.outreach:
        console.print(
            Panel(
                f"[bold]Subject:[/bold] {brief.outreach.subject}\n\n{brief.outreach.body}",
                title="Outreach draft",
                border_style="green",
            )
        )

    console.print(Panel(brief.next_action, title="Recommended next action", border_style="yellow"))


if __name__ == "__main__":
    app()
