"""Shared test fixtures: an in-memory seeded CRM and a scripted fake provider.

Every test runs with zero network calls. The agent loop is exercised against a
``FakeProvider`` whose turns are scripted, so tool-use behaviour is fully
deterministic.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from sales_research_agent.config import Settings
from sales_research_agent.mcp_server.crm import CRMRepository
from sales_research_agent.mcp_server.db import Database
from sales_research_agent.mcp_server.seed import seed_database
from sales_research_agent.providers.base import Message, ToolSpec, TurnResult, Usage


@pytest.fixture
def db() -> Iterator[Database]:
    """Provide a fresh in-memory database seeded from the committed fixtures."""
    database = Database.connect(":memory:")
    seed_database(database)
    yield database
    database.close()


@pytest.fixture
def repo(db: Database) -> CRMRepository:
    """Provide a CRM repository over the seeded in-memory database."""
    return CRMRepository(db)


@pytest.fixture
def settings() -> Settings:
    """Provide settings with a small iteration budget for fast tests."""
    return Settings(agent_max_iterations=6, anthropic_api_key="test-key")


class FakeProvider:
    """A scripted :class:`LLMProvider` that returns pre-baked turns in order."""

    name = "fake"

    def __init__(self, turns: list[TurnResult]) -> None:
        """Initialise with the turns to replay.

        Args:
            turns: The sequence of turn results, returned one per call.
        """
        self._turns = list(turns)
        self.calls = 0
        self.received_messages: list[list[Message]] = []

    async def run_turn(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> TurnResult:
        """Return the next scripted turn.

        Args:
            system: Ignored (kept for protocol compatibility).
            messages: Recorded for assertions.
            tools: Ignored.

        Returns:
            The next scripted turn result.

        Raises:
            AssertionError: If the script is exhausted (loop ran too long).
        """
        self.received_messages.append(list(messages))
        if self.calls >= len(self._turns):
            raise AssertionError("FakeProvider script exhausted — agent looped unexpectedly.")
        turn = self._turns[self.calls]
        self.calls += 1
        return turn


@pytest.fixture
def usage() -> Usage:
    """A small reusable usage record for scripted turns."""
    return Usage(input_tokens=100, output_tokens=50)
