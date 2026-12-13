"""Tests for the Typer CLI using the in-process test runner (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from sales_research_agent import cli
from sales_research_agent.config import Settings
from sales_research_agent.mcp_server.crm import CRMRepository
from sales_research_agent.mcp_server.db import Database
from sales_research_agent.mcp_server.seed import seed_database
from sales_research_agent.models import (
    FitAssessment,
    OutreachDraft,
    ResearchBrief,
    Seniority,
    TargetContact,
)
from sales_research_agent.providers.base import ToolCall, TurnResult, Usage
from tests.conftest import FakeProvider

runner = CliRunner()
_USAGE = Usage(input_tokens=10, output_tokens=5)


def test_seed_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "crm.db"
    monkeypatch.setenv("CRM_DB_PATH", str(db_path))
    result = runner.invoke(cli.app, ["seed"])
    assert result.exit_code == 0
    assert "Database ready" in result.stdout
    assert db_path.exists()


def _build_brief(repo: CRMRepository) -> ResearchBrief:
    import asyncio

    async def go() -> ResearchBrief:
        account = await repo.get_account("acme-robotics")
        signals = await repo.get_account_signals("acme-robotics", since_days=3650)
        contacts = await repo.list_contacts("acme-robotics", seniority=Seniority.VP)
        c, s = contacts[0], signals[0]
        return ResearchBrief(
            account=account,
            overview="Acme builds robots.",
            detected_signals=[s],
            target_contacts=[
                TargetContact(
                    contact_id=c.contact_id,
                    name=c.name,
                    title=c.title,
                    seniority=c.seniority,
                    rationale="Decision-maker.",
                )
            ],
            fit=FitAssessment(score=5, summary="Strong fit."),
            outreach=OutreachDraft(
                to_contact_id=c.contact_id,
                subject="Hi",
                body="Congrats on the raise.",
                referenced_signal_id=s.signal_id,
            ),
            next_action="Send email.",
        )

    return asyncio.run(go())


def _scripted_turns(brief: ResearchBrief) -> list[TurnResult]:
    research = TurnResult(
        tool_calls=[
            ToolCall(id="t1", name="get_account", arguments={"account_id": "acme-robotics"}),
            ToolCall(
                id="t2",
                name="get_account_signals",
                arguments={"account_id": "acme-robotics", "since_days": 3650},
            ),
            ToolCall(
                id="t3",
                name="list_contacts",
                arguments={"account_id": "acme-robotics", "seniority": "VP"},
            ),
        ],
        usage=_USAGE,
    )
    submit = TurnResult(
        tool_calls=[
            ToolCall(
                id="submit", name="submit_research_brief", arguments=brief.model_dump(mode="json")
            )
        ],
        usage=_USAGE,
    )
    return [research, submit]


def test_research_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "crm.db"
    database = Database.connect(db_path)
    seed_database(database)
    repo = CRMRepository(database)
    brief = _build_brief(repo)
    database.close()

    monkeypatch.setenv("CRM_DB_PATH", str(db_path))
    monkeypatch.setattr(cli, "build_provider", lambda _s: FakeProvider(_scripted_turns(brief)))

    result = runner.invoke(cli.app, ["research", "Acme Robotics"])
    assert result.exit_code == 0, result.stdout
    assert "Research brief" in result.stdout
    assert "Outreach draft" in result.stdout


def test_research_command_missing_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "crm.db"
    monkeypatch.setenv("CRM_DB_PATH", str(db_path))

    def _raise(_s: Settings) -> object:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr(cli, "build_provider", _raise)
    result = runner.invoke(cli.app, ["research", "Acme Robotics"])
    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY" in result.stdout


def test_serve_mcp_command(monkeypatch: pytest.MonkeyPatch) -> None:
    import sales_research_agent.mcp_server.server as server_mod

    called = {"ran": False}

    def _fake_main() -> None:
        called["ran"] = True

    monkeypatch.setattr(server_mod, "main", _fake_main)
    result = runner.invoke(cli.app, ["serve-mcp"])
    assert result.exit_code == 0
    assert called["ran"] is True
