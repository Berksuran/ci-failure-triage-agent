"""Dry-run sink. Prints the neutral message and the Slack rendering. Posts nothing."""

from triage.notify.message import TriageMessage, render_preview


class ConsoleNotifier:
    async def notify(self, message: TriageMessage, *, send: bool) -> str:
        preview = render_preview(message)
        if send:
            return "Console sink does not post. No message was sent.\n\n" + preview
        return preview
