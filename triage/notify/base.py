"""Outbound notification. A new sink implements notify and nothing else.

console is the dry-run default. Slack is one sink. A webhook sink can implement
the same method later without a graph change. send=True is the only path that
may leave the process.
"""

from typing import Protocol

from triage.notify.message import TriageMessage


class Notifier(Protocol):
    async def notify(self, message: TriageMessage, *, send: bool) -> str:
        """Return the text shown to the operator. Post only when send is true."""
