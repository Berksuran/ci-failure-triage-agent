"""CI source adapter. One method: turn a run reference into a FailureEvent.

A webhook-style notifier is a separate interface. This one is only for reading
a failure. passed_on_retry is filled here, not in the graph, because GitHub
attempts and a future Azure retry are not the same fields.
"""

from typing import Protocol

from triage.events import FailureEvent


class FailureSource(Protocol):
    async def fetch(self, run_ref: str) -> FailureEvent:
        """Fetch logs and attempt history for one run reference."""
