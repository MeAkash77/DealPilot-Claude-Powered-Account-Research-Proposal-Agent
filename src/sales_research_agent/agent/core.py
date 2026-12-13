"""The provider-agnostic research agent loop.

``ResearchAgent`` runs the classic tool-use loop: send the goal + tool specs to
the provider, execute any tool calls it requests against the CRM, feed the
results back, and repeat until the model calls the terminal
``submit_research_brief`` tool — or a max-iteration guard trips.

A guardrail validates the submitted brief against the *provenance* recorded by
the toolbox: every account / contact / signal id the brief references must have
appeared in a real tool result. A brief that fails is rejected back to the model
to correct, so the "never invent data" rule is enforced in code, not just prose.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, ValidationError

from sales_research_agent.agent.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_goal
from sales_research_agent.agent.tools import SUBMIT_TOOL_NAME, Provenance, Toolbox
from sales_research_agent.config import Settings
from sales_research_agent.logging import get_logger
from sales_research_agent.mcp_server.crm import CRMRepository
from sales_research_agent.models import ResearchBrief
from sales_research_agent.providers.base import (
    LLMProvider,
    Message,
    ToolResultBlock,
    Usage,
)

log = get_logger(__name__)


class AgentError(RuntimeError):
    """Raised when the agent cannot produce a valid brief within its budget."""


class AgentResult(BaseModel):
    """The outcome of an agent run: the brief plus run telemetry."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    brief: ResearchBrief
    usage: Usage
    iterations: int
    tool_calls: list[str]
    prompt_version: str = PROMPT_VERSION


def _validate_provenance(brief: ResearchBrief, prov: Provenance) -> list[str]:
    """Check that every id the brief references came from a tool result.

    Args:
        brief: The submitted brief.
        prov: The provenance accumulated during the run.

    Returns:
        A list of human-readable violations (empty if the brief is clean).
    """
    violations: list[str] = []

    if brief.account is not None and brief.account.account_id not in prov.account_ids:
        violations.append(f"account_id {brief.account.account_id!r} was never returned by a tool.")
    for tc in brief.target_contacts:
        if tc.contact_id not in prov.contact_ids:
            violations.append(f"contact_id {tc.contact_id!r} was never returned by a tool.")
    for sig in brief.detected_signals:
        if sig.signal_id not in prov.signal_ids:
            violations.append(f"signal_id {sig.signal_id!r} was never returned by a tool.")
    if brief.outreach is not None:
        ref = brief.outreach.referenced_signal_id
        if ref and ref not in prov.signal_ids:
            violations.append(f"outreach references signal_id {ref!r} which no tool returned.")
        to = brief.outreach.to_contact_id
        if to and to not in prov.contact_ids:
            violations.append(f"outreach is addressed to contact_id {to!r} which no tool returned.")
    return violations


class ResearchAgent:
    """Drives a provider through a tool-use loop to produce a research brief."""

    def __init__(self, provider: LLMProvider, repo: CRMRepository, settings: Settings) -> None:
        """Wire the agent to a provider and CRM.

        Args:
            provider: The LLM provider implementation.
            repo: The CRM repository the tools operate on.
            settings: Application settings (max iterations etc.).
        """
        self._provider = provider
        self._repo = repo
        self._settings = settings

    async def research(self, goal: str) -> AgentResult:
        """Run the agent to completion for one research goal.

        Args:
            goal: A target account name, account id, or ICP query.

        Returns:
            The agent result containing the validated brief and telemetry.

        Raises:
            AgentError: If no valid brief is produced within the iteration budget.
        """
        toolbox = Toolbox(self._repo)
        specs = toolbox.specs()
        messages: list[Message] = [Message.user_text(build_user_goal(goal))]
        usage = Usage()
        called: list[str] = []

        for iteration in range(1, self._settings.agent_max_iterations + 1):
            turn = await self._provider.run_turn(SYSTEM_PROMPT, messages, specs)
            usage = usage + turn.usage
            messages.append(turn.assistant_message())

            if not turn.wants_tools:
                # The model stopped without submitting; nudge it once toward submit.
                log.debug("agent.no_tool_calls", iteration=iteration)
                messages.append(
                    Message.user_text("You must finish by calling the submit_research_brief tool.")
                )
                continue

            results: list[ToolResultBlock] = []
            for call in turn.tool_calls:
                called.append(call.name)

                if call.name == SUBMIT_TOOL_NAME:
                    brief, error = self._try_build_brief(call.arguments, toolbox.provenance)
                    if brief is not None:
                        log.info(
                            "agent.completed",
                            iteration=iteration,
                            tool_calls=len(called),
                            provider=self._provider.name,
                        )
                        return AgentResult(
                            brief=brief,
                            usage=usage,
                            iterations=iteration,
                            tool_calls=called,
                        )
                    results.append(
                        ToolResultBlock(tool_call_id=call.id, content=error, is_error=True)
                    )
                    continue

                content, is_error = await toolbox.dispatch(call)
                results.append(
                    ToolResultBlock(tool_call_id=call.id, content=content, is_error=is_error)
                )

            messages.append(Message(role="user", blocks=list(results)))

        raise AgentError(
            f"Agent did not submit a valid brief within "
            f"{self._settings.agent_max_iterations} iterations."
        )

    @staticmethod
    def _try_build_brief(
        arguments: dict[str, object], prov: Provenance
    ) -> tuple[ResearchBrief | None, str]:
        """Parse and guardrail-validate a submitted brief.

        Args:
            arguments: Raw tool arguments from the submit call.
            prov: The accumulated provenance.

        Returns:
            ``(brief, "")`` on success, or ``(None, error_message)`` to send back.
        """
        try:
            brief = ResearchBrief.model_validate(arguments)
        except ValidationError as exc:
            return None, f"The brief did not match the required schema: {exc}"

        violations = _validate_provenance(brief, prov)
        if violations:
            joined = "; ".join(violations)
            return None, (
                "Guardrail rejected the brief — it references data no tool returned: "
                f"{joined}. Re-derive using only ids from tool results, then resubmit."
            )
        return brief, ""
