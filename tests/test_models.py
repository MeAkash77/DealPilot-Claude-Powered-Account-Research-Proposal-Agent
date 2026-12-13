"""Tests for the shared pydantic models."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from sales_research_agent.models import (
    Account,
    Industry,
    Opportunity,
    OpportunityStage,
    Seniority,
)


def _account(**overrides: object) -> Account:
    base: dict[str, object] = {
        "account_id": "a1",
        "name": "Test Co",
        "industry": Industry.SOFTWARE,
        "employee_count": 100,
        "annual_revenue_usd": 10_000_000,
        "headquarters": "Austin, TX",
        "website": "https://test.example.com",
        "description": "A test company.",
        "founded_year": 2015,
        "tech_stack": ["AWS"],
    }
    base.update(overrides)
    return Account.model_validate(base)


def test_account_summary_projection() -> None:
    account = _account()
    summary = account.summary()
    assert summary.account_id == account.account_id
    assert summary.name == account.name
    assert summary.industry is Industry.SOFTWARE
    assert summary.employee_count == 100


def test_account_is_frozen() -> None:
    account = _account()
    with pytest.raises(ValidationError):
        account.name = "Mutated"  # type: ignore[misc]


def test_account_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        _account(unexpected="value")


def test_account_rejects_invalid_employee_count() -> None:
    with pytest.raises(ValidationError):
        _account(employee_count=0)


@pytest.mark.parametrize(
    ("stage", "expected_open"),
    [
        (OpportunityStage.PROSPECTING, True),
        (OpportunityStage.NEGOTIATION, True),
        (OpportunityStage.CLOSED_WON, False),
        (OpportunityStage.CLOSED_LOST, False),
    ],
)
def test_opportunity_is_open(stage: OpportunityStage, expected_open: bool) -> None:
    opp = Opportunity(
        opportunity_id="o1",
        account_id="a1",
        name="Deal",
        stage=stage,
        amount_usd=1000,
        close_date=date(2026, 9, 1),
        owner="Rep",
    )
    assert opp.is_open is expected_open


def test_seniority_enum_values() -> None:
    assert Seniority.C_LEVEL.value == "C-Level"
    assert Seniority("VP") is Seniority.VP
