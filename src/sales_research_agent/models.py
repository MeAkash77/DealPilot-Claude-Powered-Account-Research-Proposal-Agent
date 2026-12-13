"""Shared pydantic v2 data models.

Every value that crosses a module boundary is one of these models — never a
bare ``dict``. They are used by the CRM repository, the MCP tools, the agent,
and the eval layer alike, so the same vocabulary (``Account``, ``Contact``,
``Signal``, ``ResearchBrief`` …) flows end to end.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    """Base for immutable value objects with strict validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Seniority(StrEnum):
    """Decision-making seniority of a contact, ordered low to high."""

    IC = "IC"
    MANAGER = "Manager"
    DIRECTOR = "Director"
    VP = "VP"
    C_LEVEL = "C-Level"


class Industry(StrEnum):
    """Coarse industry classification for firmographic filtering."""

    SOFTWARE = "Software"
    FINTECH = "Fintech"
    HEALTHCARE = "Healthcare"
    LOGISTICS = "Logistics"
    MANUFACTURING = "Manufacturing"
    RETAIL = "Retail"
    ENERGY = "Energy"
    MEDIA = "Media"
    EDUCATION = "Education"
    TELECOM = "Telecom"


class SignalType(StrEnum):
    """Category of a buying / intent signal."""

    FUNDING = "funding"
    EXEC_HIRE = "exec_hire"
    HIRING_SURGE = "hiring_surge"
    TECH_ADOPTION = "tech_adoption"
    EXPANSION = "expansion"
    PRODUCT_LAUNCH = "product_launch"
    LAYOFFS = "layoffs"


class OpportunityStage(StrEnum):
    """Sales pipeline stage of an opportunity."""

    PROSPECTING = "prospecting"
    QUALIFICATION = "qualification"
    PROPOSAL = "proposal"
    NEGOTIATION = "negotiation"
    CLOSED_WON = "closed_won"
    CLOSED_LOST = "closed_lost"


class ActivityType(StrEnum):
    """Type of activity the agent can log back to the CRM."""

    RESEARCH = "research"
    OUTREACH = "outreach"
    CALL = "call"
    NOTE = "note"


class AccountSummary(_Frozen):
    """Lightweight account record returned by search."""

    account_id: str
    name: str
    industry: Industry
    employee_count: int = Field(ge=1)
    headquarters: str


class Account(_Frozen):
    """Full firmographics for a single company."""

    account_id: str
    name: str
    industry: Industry
    employee_count: int = Field(ge=1)
    annual_revenue_usd: int = Field(ge=0)
    headquarters: str
    website: str
    description: str
    founded_year: int = Field(ge=1800, le=2100)
    tech_stack: list[str] = Field(default_factory=list)

    def summary(self) -> AccountSummary:
        """Project this account down to an :class:`AccountSummary`.

        Returns:
            The lightweight summary view.
        """
        return AccountSummary(
            account_id=self.account_id,
            name=self.name,
            industry=self.industry,
            employee_count=self.employee_count,
            headquarters=self.headquarters,
        )


class Contact(_Frozen):
    """A person at an account."""

    contact_id: str
    account_id: str
    name: str
    title: str
    seniority: Seniority
    department: str
    email: str
    linkedin_url: str | None = None


class Opportunity(_Frozen):
    """An open or closed sales opportunity at an account."""

    opportunity_id: str
    account_id: str
    name: str
    stage: OpportunityStage
    amount_usd: int = Field(ge=0)
    close_date: date
    owner: str

    @property
    def is_open(self) -> bool:
        """Whether the opportunity is still in flight.

        Returns:
            ``True`` unless the stage is closed-won or closed-lost.
        """
        return self.stage not in (OpportunityStage.CLOSED_WON, OpportunityStage.CLOSED_LOST)


class Signal(_Frozen):
    """A buying / intent signal detected for an account."""

    signal_id: str
    account_id: str
    signal_type: SignalType
    headline: str
    detail: str
    detected_on: date
    source: str


class ActivityRecord(_Frozen):
    """An activity persisted back to the CRM by the agent (write path)."""

    activity_id: str
    account_id: str
    activity_type: ActivityType
    summary: str
    created_at: datetime


# --- Agent output models -------------------------------------------------------


class TargetContact(BaseModel):
    """A recommended contact to target, with the agent's rationale."""

    model_config = ConfigDict(extra="forbid")

    contact_id: str
    name: str
    title: str
    seniority: Seniority
    rationale: str = Field(description="Why this person is the right decision-maker to target.")


class OutreachDraft(BaseModel):
    """A personalized outreach message grounded in a real, detected signal."""

    model_config = ConfigDict(extra="forbid")

    to_contact_id: str
    subject: str
    body: str
    referenced_signal_id: str = Field(
        description="The signal_id the outreach is built around; must trace to a tool result."
    )


class FitAssessment(BaseModel):
    """The agent's qualitative + scored read on account fit."""

    model_config = ConfigDict(extra="forbid")

    score: int = Field(ge=1, le=5, description="1 = poor fit, 5 = excellent fit.")
    summary: str


class ResearchBrief(BaseModel):
    """The structured deliverable produced by the agent for one account."""

    model_config = ConfigDict(extra="forbid")

    account: Account | None = Field(
        default=None, description="The researched account; None if it could not be found."
    )
    overview: str = Field(description="Two-to-four sentence account overview.")
    detected_signals: list[Signal] = Field(default_factory=list)
    target_contacts: list[TargetContact] = Field(default_factory=list)
    fit: FitAssessment
    outreach: OutreachDraft | None = Field(
        default=None, description="The outreach draft; None when there is no account to draft for."
    )
    next_action: str = Field(description="The single recommended next action for the rep.")
    logged_activity_id: str | None = Field(
        default=None, description="Set once the brief is recorded via log_activity."
    )
