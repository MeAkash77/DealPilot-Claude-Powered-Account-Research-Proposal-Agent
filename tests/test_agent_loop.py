"""Tests for the provider-agnostic agent loop and its guardrail.

The agent runs against a scripted :class:`FakeProvider`, so we control exactly
what tool calls and final brief the "model" produces and assert the loop, the
provenance guardrail, and error recovery behave correctly — with no network.
"""

from __future__ import annotations

import pytest

from sales_research_agent.agent.core import AgentError, ResearchAgent
from sales_research_agent.agent.tools import SUBMIT_TOOL_NAME
from sales_research_agent.config import Settings
from sales_research_agent.mcp_server.crm import CRMRepository
from sales_research_agent.models import (
    FitAssessment,
    OutreachDraft,
    ResearchBrief,
    Seniority,
    TargetContact,
)
from sales_research_agent.providers.base import ToolCall, TurnResult, Usage
from tests.conftest import FakeProvider

pytestmark = pytest.mark.asyncio

_USAGE = Usage(input_tokens=100, output_tokens=50)


def _research_turn() -> TurnResult:
    """A turn that gathers all the data the agent needs for Acme Robotics."""
    return TurnResult(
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
            ToolCall(
                id="t4",
                name="log_activity",
                arguments={
                    "account_id": "acme-robotics",
                    "summary": "Researched Acme Robotics",
                    "activity_type": "research",
                },
            ),
        ],
        usage=_USAGE,
    )


async def _valid_brief(repo: CRMRepository) -> ResearchBrief:
    account = await repo.get_account("acme-robotics")
    signals = await repo.get_account_signals("acme-robotics", since_days=3650)
    contacts = await repo.list_contacts("acme-robotics", seniority=Seniority.VP)
    contact = contacts[0]
    signal = signals[0]
    return ResearchBrief(
        account=account,
        overview="Acme Robotics builds warehouse automation.",
        detected_signals=[signal],
        target_contacts=[
            TargetContact(
                contact_id=contact.contact_id,
                name=contact.name,
                title=contact.title,
                seniority=contact.seniority,
                rationale="Owns the engineering org that would buy a data platform.",
            )
        ],
        fit=FitAssessment(score=5, summary="Strong fit on size and recent funding."),
        outreach=OutreachDraft(
            to_contact_id=contact.contact_id,
            subject="Scaling Acme's data team after the Series C",
            body="Congrats on the raise — happy to share how we help here.",
            referenced_signal_id=signal.signal_id,
        ),
        next_action="Send the outreach email this week.",
    )


def _submit_turn(brief: ResearchBrief) -> TurnResult:
    return TurnResult(
        tool_calls=[
            ToolCall(
                id="submit",
                name=SUBMIT_TOOL_NAME,
                arguments=brief.model_dump(mode="json"),
            )
        ],
        usage=_USAGE,
    )


async def test_happy_path_produces_brief(repo: CRMRepository, settings: Settings) -> None:
    brief = await _valid_brief(repo)
    provider = FakeProvider([_research_turn(), _submit_turn(brief)])
    agent = ResearchAgent(provider, repo, settings)

    result = await agent.research("Research Acme Robotics")

    assert result.brief.account is not None
    assert result.brief.account.account_id == "acme-robotics"
    assert result.iterations == 2
    assert "get_account" in result.tool_calls
    assert SUBMIT_TOOL_NAME in result.tool_calls
    assert result.usage.input_tokens == 200  # two turns accumulated


async def test_multi_tool_sequence_recorded(repo: CRMRepository, settings: Settings) -> None:
    brief = await _valid_brief(repo)
    provider = FakeProvider([_research_turn(), _submit_turn(brief)])
    agent = ResearchAgent(provider, repo, settings)

    result = await agent.research("Research Acme Robotics")

    for expected in ("get_account", "get_account_signals", "list_contacts", "log_activity"):
        assert expected in result.tool_calls


async def test_guardrail_rejects_hallucinated_contact(
    repo: CRMRepository, settings: Settings
) -> None:
    good = await _valid_brief(repo)
    bad = good.model_copy(
        update={
            "target_contacts": [
                TargetContact(
                    contact_id="ghost-contact",
                    name="Imaginary Person",
                    title="VP",
                    seniority=Seniority.VP,
                    rationale="fabricated",
                )
            ]
        }
    )
    provider = FakeProvider([_research_turn(), _submit_turn(bad), _submit_turn(good)])
    agent = ResearchAgent(provider, repo, settings)

    result = await agent.research("Research Acme Robotics")

    # The bad submit was rejected; the agent recovered and submitted the good one.
    assert result.iterations == 3
    assert result.tool_calls.count(SUBMIT_TOOL_NAME) == 2
    # The rejection was fed back as an error tool_result.
    last_messages = provider.received_messages[-1]
    serialized = str([b.model_dump() for m in last_messages for b in m.blocks])
    assert "Guardrail rejected" in serialized


async def test_account_not_found_recovers_without_hallucinating(
    repo: CRMRepository, settings: Settings
) -> None:
    search_turn = TurnResult(
        tool_calls=[
            ToolCall(id="s1", name="search_accounts", arguments={"query": "Nonexistent Megacorp"})
        ],
        usage=_USAGE,
    )
    not_found_brief = ResearchBrief(
        account=None,
        overview="No matching account was found in the CRM for the requested company.",
        detected_signals=[],
        target_contacts=[],
        fit=FitAssessment(score=1, summary="Account not present; cannot assess fit."),
        outreach=None,
        next_action="Enrich the account manually or confirm the company name.",
    )
    provider = FakeProvider([search_turn, _submit_turn(not_found_brief)])
    agent = ResearchAgent(provider, repo, settings)

    result = await agent.research("Research Nonexistent Megacorp")

    assert result.brief.account is None
    assert result.brief.fit.score == 1
    assert result.brief.outreach is None


async def test_max_iterations_raises(repo: CRMRepository) -> None:
    settings = Settings(agent_max_iterations=3, anthropic_api_key="k")
    # Turns with text but no tool calls: the agent nudges and never finishes.
    turns = [TurnResult(text="thinking...", usage=_USAGE) for _ in range(3)]
    provider = FakeProvider(turns)
    agent = ResearchAgent(provider, repo, settings)

    with pytest.raises(AgentError):
        await agent.research("Research Acme Robotics")
    assert provider.calls == 3
