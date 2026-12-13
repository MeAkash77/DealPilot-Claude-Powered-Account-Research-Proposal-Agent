"""SQLite connection management and schema creation.

This is the lowest layer of the CRM stack. It knows about connections and
tables but nothing about pydantic models or MCP — those live above it. The
:class:`Database` works equally for an in-memory test DB (``:memory:``) and the
file-backed demo DB.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    account_id        TEXT PRIMARY KEY,
    name              TEXT NOT NULL,
    industry          TEXT NOT NULL,
    employee_count    INTEGER NOT NULL,
    annual_revenue_usd INTEGER NOT NULL,
    headquarters      TEXT NOT NULL,
    website           TEXT NOT NULL,
    description       TEXT NOT NULL,
    founded_year      INTEGER NOT NULL,
    tech_stack        TEXT NOT NULL  -- JSON-encoded list[str]
);

CREATE TABLE IF NOT EXISTS contacts (
    contact_id   TEXT PRIMARY KEY,
    account_id   TEXT NOT NULL REFERENCES accounts(account_id),
    name         TEXT NOT NULL,
    title        TEXT NOT NULL,
    seniority    TEXT NOT NULL,
    department   TEXT NOT NULL,
    email        TEXT NOT NULL,
    linkedin_url TEXT
);

CREATE TABLE IF NOT EXISTS opportunities (
    opportunity_id TEXT PRIMARY KEY,
    account_id     TEXT NOT NULL REFERENCES accounts(account_id),
    name           TEXT NOT NULL,
    stage          TEXT NOT NULL,
    amount_usd     INTEGER NOT NULL,
    close_date     TEXT NOT NULL,
    owner          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS signals (
    signal_id    TEXT PRIMARY KEY,
    account_id   TEXT NOT NULL REFERENCES accounts(account_id),
    signal_type  TEXT NOT NULL,
    headline     TEXT NOT NULL,
    detail       TEXT NOT NULL,
    detected_on  TEXT NOT NULL,
    source       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS activities (
    activity_id   TEXT PRIMARY KEY,
    account_id    TEXT NOT NULL REFERENCES accounts(account_id),
    activity_type TEXT NOT NULL,
    summary       TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_contacts_account ON contacts(account_id);
CREATE INDEX IF NOT EXISTS idx_opps_account ON opportunities(account_id);
CREATE INDEX IF NOT EXISTS idx_signals_account ON signals(account_id);
CREATE INDEX IF NOT EXISTS idx_activities_account ON activities(account_id);
"""


class Database:
    """Owns a single SQLite connection and the schema lifecycle.

    Attributes:
        connection: The underlying sqlite3 connection (row factory: ``Row``).
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        """Wrap an existing connection.

        Args:
            connection: A configured sqlite3 connection.
        """
        self.connection = connection

    @classmethod
    def connect(cls, db_path: Path | str = ":memory:") -> Database:
        """Open a connection and apply pragmatic defaults.

        Args:
            db_path: Filesystem path, or ``":memory:"`` for an ephemeral DB.

        Returns:
            A ready-to-use :class:`Database`.
        """
        if db_path != ":memory:":
            path = Path(db_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            db_path = str(path)

        connection = sqlite3.connect(db_path, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON;")
        return cls(connection)

    def create_schema(self) -> None:
        """Create all tables and indexes if they do not already exist."""
        self.connection.executescript(_SCHEMA)
        self.connection.commit()

    def reset(self) -> None:
        """Drop all rows from every table (used by re-seeding)."""
        for table in ("activities", "signals", "opportunities", "contacts", "accounts"):
            self.connection.execute(f"DELETE FROM {table};")
        self.connection.commit()

    def close(self) -> None:
        """Close the underlying connection."""
        self.connection.close()
