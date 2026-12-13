"""Load committed JSON fixtures into the CRM database.

The fixtures in ``data/seed/`` are the single source of demo data. Seeding is
idempotent: it resets the tables first, so re-running always yields the same DB.
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from sales_research_agent.mcp_server.crm import CRMRepository
from sales_research_agent.mcp_server.db import Database
from sales_research_agent.models import Account, Contact, Opportunity, Signal


def _seed_dir() -> Path:
    """Locate the committed seed directory.

    Resolves relative to the repository root (``data/seed``) so it works from a
    git checkout. Falls back to the package-relative path if installed.

    Returns:
        Path to the directory holding the seed JSON files.
    """
    repo_dir = Path(__file__).resolve().parents[3] / "data" / "seed"
    if repo_dir.exists():
        return repo_dir
    # Fallback for installed distributions that ship the data as package data.
    return Path(str(resources.files("sales_research_agent") / "data" / "seed"))


def _load(name: str, seed_dir: Path) -> list[dict[str, object]]:
    """Read and parse one fixture file.

    Args:
        name: Fixture base name (without extension).
        seed_dir: Directory containing the fixtures.

    Returns:
        The parsed list of records.
    """
    raw = (seed_dir / f"{name}.json").read_text(encoding="utf-8")
    data: list[dict[str, object]] = json.loads(raw)
    return data


def seed_database(db: Database, seed_dir: Path | None = None) -> dict[str, int]:
    """Reset and populate the database from JSON fixtures.

    Args:
        db: The database to seed (schema is created if absent).
        seed_dir: Optional override for the fixtures directory (tests use this).

    Returns:
        A mapping of entity name to number of rows inserted.
    """
    seed_dir = seed_dir or _seed_dir()
    db.create_schema()
    db.reset()
    repo = CRMRepository(db)

    accounts = [Account.model_validate(r) for r in _load("accounts", seed_dir)]
    contacts = [Contact.model_validate(r) for r in _load("contacts", seed_dir)]
    opportunities = [Opportunity.model_validate(r) for r in _load("opportunities", seed_dir)]
    signals = [Signal.model_validate(r) for r in _load("signals", seed_dir)]

    for account in accounts:
        repo.insert_account(account)
    for contact in contacts:
        repo.insert_contact(contact)
    for opp in opportunities:
        repo.insert_opportunity(opp)
    for signal in signals:
        repo.insert_signal(signal)
    repo.commit()

    return {
        "accounts": len(accounts),
        "contacts": len(contacts),
        "opportunities": len(opportunities),
        "signals": len(signals),
    }
