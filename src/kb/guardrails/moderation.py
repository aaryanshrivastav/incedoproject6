"""Output moderation hook (D-094).

A real adapter (for example Llama Guard) is deferred. ``NullModerator`` allows everything and
``BlockingModerator`` is a test double that blocks everything, so the wiring is tested now.
"""

from typing import Protocol, runtime_checkable


class ModerationError(Exception):
    """The moderator failed; the output guard applies GUARD_FAIL_MODE."""


@runtime_checkable
class OutputModerator(Protocol):
    """Decides whether an answer may be shown."""

    async def blocks(self, text: str) -> bool:
        """True when ``text`` must not be shown. Raises ``ModerationError`` on failure."""
        ...


class NullModerator:
    """Allows every answer."""

    async def blocks(self, text: str) -> bool:
        """Never blocks."""
        return False


class BlockingModerator:
    """Test double: blocks every answer."""

    async def blocks(self, text: str) -> bool:
        """Always blocks."""
        return True
