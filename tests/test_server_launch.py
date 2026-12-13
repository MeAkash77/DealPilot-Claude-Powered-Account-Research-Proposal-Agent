"""Tests for the standalone server launch helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import sales_research_agent.mcp_server.server as server_mod
from sales_research_agent.config import Settings


def test_build_default_server_seeds_then_reuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "crm.db"
    monkeypatch.setattr(server_mod, "load_settings", lambda: Settings(crm_db_path=db_path))

    # First build seeds an empty DB.
    server = server_mod.build_default_server()
    assert server.name == "crm-research"
    assert db_path.exists()

    # Second build finds rows and skips seeding (covers the already-seeded branch).
    server2 = server_mod.build_default_server()
    assert server2.name == "crm-research"


def test_main_runs_server(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = {"called": False}
    fake_server = SimpleNamespace(run=lambda: ran.__setitem__("called", True))
    monkeypatch.setattr(server_mod, "build_default_server", lambda: fake_server)

    server_mod.main()
    assert ran["called"] is True
