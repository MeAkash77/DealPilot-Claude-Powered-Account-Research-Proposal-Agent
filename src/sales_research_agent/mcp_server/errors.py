"""Typed CRM errors surfaced as proper MCP tool errors.

The agent is expected to recover gracefully from these (e.g. an account that
genuinely does not exist), so they carry enough context for the model to reason
about — not just a bare string.
"""

from __future__ import annotations


class CRMError(Exception):
    """Base class for all CRM data-access errors."""


class AccountNotFoundError(CRMError):
    """Raised when an account id does not exist in the CRM."""

    def __init__(self, account_id: str) -> None:
        """Initialise with the missing account id.

        Args:
            account_id: The id that could not be found.
        """
        self.account_id = account_id
        super().__init__(f"No account found with account_id={account_id!r}.")


class ContactNotFoundError(CRMError):
    """Raised when a contact id does not exist in the CRM."""

    def __init__(self, contact_id: str) -> None:
        """Initialise with the missing contact id.

        Args:
            contact_id: The id that could not be found.
        """
        self.contact_id = contact_id
        super().__init__(f"No contact found with contact_id={contact_id!r}.")
