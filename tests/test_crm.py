"""Tests for the CRM repository (happy paths and typed errors)."""

from __future__ import annotations

import pytest

from sales_research_agent.mcp_server.crm import CRMRepository
from sales_research_agent.mcp_server.errors import AccountNotFoundError, ContactNotFoundError
from sales_research_agent.models import ActivityType, Industry, Seniority

pytestmark = pytest.mark.asyncio


async def test_search_accounts_by_query(repo: CRMRepository) -> None:
    results = await repo.search_accounts("warehouse")
    ids = {r.account_id for r in results}
    assert "acme-robotics" in ids


async def test_search_accounts_industry_filter(repo: CRMRepository) -> None:
    results = await repo.search_accounts("", industry=Industry.FINTECH)
    assert results
    assert all(r.industry is Industry.FINTECH for r in results)


async def test_search_accounts_employee_bounds(repo: CRMRepository) -> None:
    results = await repo.search_accounts("", min_employees=5000)
    assert all(r.employee_count >= 5000 for r in results)
    assert results == sorted(results, key=lambda r: r.employee_count, reverse=True)


async def test_get_account_found(repo: CRMRepository) -> None:
    account = await repo.get_account("acme-robotics")
    assert account.name == "Acme Robotics"
    assert "AWS" in account.tech_stack


async def test_get_account_not_found(repo: CRMRepository) -> None:
    with pytest.raises(AccountNotFoundError) as exc:
        await repo.get_account("does-not-exist")
    assert exc.value.account_id == "does-not-exist"


async def test_list_contacts_and_seniority_filter(repo: CRMRepository) -> None:
    everyone = await repo.list_contacts("acme-robotics")
    assert len(everyone) >= 3
    vps = await repo.list_contacts("acme-robotics", seniority=Seniority.VP)
    assert vps
    assert all(c.seniority is Seniority.VP for c in vps)


async def test_list_contacts_unknown_account(repo: CRMRepository) -> None:
    with pytest.raises(AccountNotFoundError):
        await repo.list_contacts("nope")


async def test_get_contact_not_found(repo: CRMRepository) -> None:
    with pytest.raises(ContactNotFoundError):
        await repo.get_contact("nope-c1")


async def test_get_open_opportunities_excludes_closed(repo: CRMRepository) -> None:
    opps = await repo.get_open_opportunities("acme-robotics")
    assert all(o.is_open for o in opps)


async def test_get_account_signals(repo: CRMRepository) -> None:
    signals = await repo.get_account_signals("acme-robotics", since_days=3650)
    assert {s.signal_id for s in signals} >= {"sig-acme-robotics-1"}
    # Most-recent-first ordering.
    dates = [s.detected_on for s in signals]
    assert dates == sorted(dates, reverse=True)


async def test_log_activity_persists(repo: CRMRepository) -> None:
    record = await repo.log_activity("acme-robotics", "Sent intro email", ActivityType.OUTREACH)
    assert record.activity_id.startswith("act-")
    assert record.account_id == "acme-robotics"
    rows = repo._conn.execute(
        "SELECT COUNT(*) FROM activities WHERE account_id = ?", ("acme-robotics",)
    ).fetchone()[0]
    assert rows == 1


async def test_log_activity_unknown_account(repo: CRMRepository) -> None:
    with pytest.raises(AccountNotFoundError):
        await repo.log_activity("nope", "x", ActivityType.NOTE)
