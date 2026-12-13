"""The CRM repository: typed query methods over the SQLite database.

This is the single implementation of all CRM logic. ``server.py`` is a thin MCP
binding over it, and the eval harness can drive it directly — so the standalone
server and the in-process path share exactly one code path.

Methods are ``async`` to keep the whole stack uniform (the MCP server and agent
loop are async); the underlying SQLite calls are fast and synchronous.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, date, datetime, timedelta

from sales_research_agent.mcp_server.db import Database
from sales_research_agent.mcp_server.errors import AccountNotFoundError, ContactNotFoundError
from sales_research_agent.models import (
    Account,
    AccountSummary,
    ActivityRecord,
    ActivityType,
    Contact,
    Industry,
    Opportunity,
    OpportunityStage,
    Seniority,
    Signal,
    SignalType,
)


def _account_from_row(row: sqlite3.Row) -> Account:
    """Build an :class:`Account` from a DB row."""
    return Account(
        account_id=row["account_id"],
        name=row["name"],
        industry=Industry(row["industry"]),
        employee_count=row["employee_count"],
        annual_revenue_usd=row["annual_revenue_usd"],
        headquarters=row["headquarters"],
        website=row["website"],
        description=row["description"],
        founded_year=row["founded_year"],
        tech_stack=list(json.loads(row["tech_stack"])),
    )


def _contact_from_row(row: sqlite3.Row) -> Contact:
    """Build a :class:`Contact` from a DB row."""
    return Contact(
        contact_id=row["contact_id"],
        account_id=row["account_id"],
        name=row["name"],
        title=row["title"],
        seniority=Seniority(row["seniority"]),
        department=row["department"],
        email=row["email"],
        linkedin_url=row["linkedin_url"],
    )


def _opportunity_from_row(row: sqlite3.Row) -> Opportunity:
    """Build an :class:`Opportunity` from a DB row."""
    return Opportunity(
        opportunity_id=row["opportunity_id"],
        account_id=row["account_id"],
        name=row["name"],
        stage=OpportunityStage(row["stage"]),
        amount_usd=row["amount_usd"],
        close_date=date.fromisoformat(row["close_date"]),
        owner=row["owner"],
    )


def _signal_from_row(row: sqlite3.Row) -> Signal:
    """Build a :class:`Signal` from a DB row."""
    return Signal(
        signal_id=row["signal_id"],
        account_id=row["account_id"],
        signal_type=SignalType(row["signal_type"]),
        headline=row["headline"],
        detail=row["detail"],
        detected_on=date.fromisoformat(row["detected_on"]),
        source=row["source"],
    )


class CRMRepository:
    """Typed read/write access to the mock CRM."""

    def __init__(self, db: Database) -> None:
        """Inject the database dependency.

        Args:
            db: The database wrapper to query against.
        """
        self._db = db

    @property
    def _conn(self) -> sqlite3.Connection:
        return self._db.connection

    # --- write path used by seeding --------------------------------------------

    def insert_account(self, account: Account) -> None:
        """Insert a single account row.

        Args:
            account: The account to persist.
        """
        self._conn.execute(
            """INSERT INTO accounts (account_id, name, industry, employee_count,
               annual_revenue_usd, headquarters, website, description, founded_year, tech_stack)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                account.account_id,
                account.name,
                account.industry.value,
                account.employee_count,
                account.annual_revenue_usd,
                account.headquarters,
                account.website,
                account.description,
                account.founded_year,
                json.dumps(account.tech_stack),
            ),
        )

    def insert_contact(self, contact: Contact) -> None:
        """Insert a single contact row.

        Args:
            contact: The contact to persist.
        """
        self._conn.execute(
            """INSERT INTO contacts (contact_id, account_id, name, title, seniority,
               department, email, linkedin_url) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                contact.contact_id,
                contact.account_id,
                contact.name,
                contact.title,
                contact.seniority.value,
                contact.department,
                contact.email,
                contact.linkedin_url,
            ),
        )

    def insert_opportunity(self, opp: Opportunity) -> None:
        """Insert a single opportunity row.

        Args:
            opp: The opportunity to persist.
        """
        self._conn.execute(
            """INSERT INTO opportunities (opportunity_id, account_id, name, stage,
               amount_usd, close_date, owner) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                opp.opportunity_id,
                opp.account_id,
                opp.name,
                opp.stage.value,
                opp.amount_usd,
                opp.close_date.isoformat(),
                opp.owner,
            ),
        )

    def insert_signal(self, signal: Signal) -> None:
        """Insert a single signal row.

        Args:
            signal: The signal to persist.
        """
        self._conn.execute(
            """INSERT INTO signals (signal_id, account_id, signal_type, headline,
               detail, detected_on, source) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                signal.signal_id,
                signal.account_id,
                signal.signal_type.value,
                signal.headline,
                signal.detail,
                signal.detected_on.isoformat(),
                signal.source,
            ),
        )

    def commit(self) -> None:
        """Commit the current transaction."""
        self._conn.commit()

    # --- read path exposed as MCP tools ----------------------------------------

    async def search_accounts(
        self,
        query: str,
        industry: Industry | None = None,
        min_employees: int | None = None,
        max_employees: int | None = None,
    ) -> list[AccountSummary]:
        """Fuzzy-search accounts by name/description with firmographic filters.

        Args:
            query: Free-text matched against name and description (case-insensitive).
            industry: Optional exact industry filter.
            min_employees: Optional lower bound on headcount.
            max_employees: Optional upper bound on headcount.

        Returns:
            Matching account summaries, ordered by headcount descending.
        """
        sql = "SELECT * FROM accounts WHERE (LOWER(name) LIKE ? OR LOWER(description) LIKE ?)"
        like = f"%{query.lower()}%"
        params: list[object] = [like, like]
        if industry is not None:
            sql += " AND industry = ?"
            params.append(industry.value)
        if min_employees is not None:
            sql += " AND employee_count >= ?"
            params.append(min_employees)
        if max_employees is not None:
            sql += " AND employee_count <= ?"
            params.append(max_employees)
        sql += " ORDER BY employee_count DESC"

        rows = self._conn.execute(sql, params).fetchall()
        return [_account_from_row(r).summary() for r in rows]

    async def get_account(self, account_id: str) -> Account:
        """Fetch full firmographics for one account.

        Args:
            account_id: The account to fetch.

        Returns:
            The full account.

        Raises:
            AccountNotFoundError: If no such account exists.
        """
        row = self._conn.execute(
            "SELECT * FROM accounts WHERE account_id = ?", (account_id,)
        ).fetchone()
        if row is None:
            raise AccountNotFoundError(account_id)
        return _account_from_row(row)

    async def list_contacts(
        self, account_id: str, seniority: Seniority | None = None
    ) -> list[Contact]:
        """List contacts at an account, optionally filtered by seniority.

        Args:
            account_id: The account whose contacts to list.
            seniority: Optional exact seniority filter.

        Returns:
            Matching contacts.

        Raises:
            AccountNotFoundError: If the account does not exist.
        """
        await self.get_account(account_id)  # validates existence
        sql = "SELECT * FROM contacts WHERE account_id = ?"
        params: list[object] = [account_id]
        if seniority is not None:
            sql += " AND seniority = ?"
            params.append(seniority.value)
        rows = self._conn.execute(sql, params).fetchall()
        return [_contact_from_row(r) for r in rows]

    async def get_contact(self, contact_id: str) -> Contact:
        """Fetch a single contact by id.

        Args:
            contact_id: The contact to fetch.

        Returns:
            The contact.

        Raises:
            ContactNotFoundError: If no such contact exists.
        """
        row = self._conn.execute(
            "SELECT * FROM contacts WHERE contact_id = ?", (contact_id,)
        ).fetchone()
        if row is None:
            raise ContactNotFoundError(contact_id)
        return _contact_from_row(row)

    async def get_open_opportunities(self, account_id: str) -> list[Opportunity]:
        """List the open opportunities at an account.

        Args:
            account_id: The account whose opportunities to list.

        Returns:
            Opportunities not in a closed stage.

        Raises:
            AccountNotFoundError: If the account does not exist.
        """
        await self.get_account(account_id)
        rows = self._conn.execute(
            """SELECT * FROM opportunities
               WHERE account_id = ? AND stage NOT IN (?, ?)
               ORDER BY amount_usd DESC""",
            (account_id, OpportunityStage.CLOSED_WON.value, OpportunityStage.CLOSED_LOST.value),
        ).fetchall()
        return [_opportunity_from_row(r) for r in rows]

    async def get_account_signals(self, account_id: str, since_days: int = 90) -> list[Signal]:
        """Return buying/intent signals for an account within a recency window.

        Args:
            account_id: The account whose signals to fetch.
            since_days: Only return signals detected within this many days.

        Returns:
            Matching signals, most recent first.

        Raises:
            AccountNotFoundError: If the account does not exist.
        """
        await self.get_account(account_id)
        cutoff = (date.today() - timedelta(days=since_days)).isoformat()
        rows = self._conn.execute(
            """SELECT * FROM signals
               WHERE account_id = ? AND detected_on >= ?
               ORDER BY detected_on DESC""",
            (account_id, cutoff),
        ).fetchall()
        return [_signal_from_row(r) for r in rows]

    async def log_activity(
        self, account_id: str, summary: str, activity_type: ActivityType
    ) -> ActivityRecord:
        """Persist a research/outreach activity back to the CRM (write tool).

        Args:
            account_id: The account the activity relates to.
            summary: Human-readable summary of what happened.
            activity_type: The kind of activity.

        Returns:
            The persisted activity record.

        Raises:
            AccountNotFoundError: If the account does not exist.
        """
        await self.get_account(account_id)
        record = ActivityRecord(
            activity_id=f"act-{uuid.uuid4().hex[:12]}",
            account_id=account_id,
            activity_type=activity_type,
            summary=summary,
            created_at=datetime.now(UTC),
        )
        self._conn.execute(
            """INSERT INTO activities (activity_id, account_id, activity_type, summary, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (
                record.activity_id,
                record.account_id,
                record.activity_type.value,
                record.summary,
                record.created_at.isoformat(),
            ),
        )
        self._conn.commit()
        return record
