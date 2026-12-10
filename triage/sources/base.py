"""CI source adapter. One method: turn a run reference into a FailureEvent.

A webhook-style notifier is a separate interface. This one is only for reading
a failure. passed_on_retry is filled here, not in the graph, because GitHub
attempts and a future Azure retry are not the same fields.

scrub_secrets runs on log text at fetch, before compress, D3, escalation,
Slack, and traces.
"""

import re
from typing import Protocol

from triage.events import FailureEvent

_PEM_CLOSED = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
    r"[\s\S]*?"
    r"-----END (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
)
_PEM_OPEN = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----[\s\S]{0,4000}"
)
_GITHUB = re.compile(r"\b(ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b")
_GITHUB_PAT = re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")
_SLACK = re.compile(r"\bxox[abprsce]-[A-Za-z0-9-]{10,}\b")
_AWS = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
_BEARER = re.compile(r"(?i)authorization:\s*bearer\s+\S+")
_USERINFO = re.compile(r"(https?://)[^\s/@]+:[^\s/@]+@")
_PASSWORD = re.compile(r"(?i)((?:^|[\s?&])(?:password|passwd|pwd)=)[^\s&]+")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")


class FailureSource(Protocol):
    async def fetch(self, run_ref: str) -> FailureEvent:
        """Fetch logs and attempt history for one run reference."""


def _add(counts: dict[str, int], key: str, found: int) -> None:
    if found:
        counts[key] = counts.get(key, 0) + found


def scrub_secrets(text: str) -> tuple[str, dict[str, int]]:
    """Replace known token shapes with [REDACTED:type] and count each type."""
    counts: dict[str, int] = {}
    text, found = _PEM_CLOSED.subn("[REDACTED:pem]", text)
    _add(counts, "pem", found)
    text, found = _PEM_OPEN.subn("[REDACTED:pem]", text)
    _add(counts, "pem", found)

    def github(match: re.Match[str]) -> str:
        kind = match.group(1)
        _add(counts, kind, 1)
        return "[REDACTED:" + kind + "]"

    text = _GITHUB.sub(github, text)
    text, found = _GITHUB_PAT.subn("[REDACTED:github_pat]", text)
    _add(counts, "github_pat", found)
    text, found = _SLACK.subn("[REDACTED:slack]", text)
    _add(counts, "slack", found)
    text, found = _AWS.subn("[REDACTED:aws_access_key]", text)
    _add(counts, "aws_access_key", found)
    text, found = _BEARER.subn("[REDACTED:bearer]", text)
    _add(counts, "bearer", found)

    def userinfo(match: re.Match[str]) -> str:
        _add(counts, "url_password", 1)
        return match.group(1) + "[REDACTED:url_password]@"

    text = _USERINFO.sub(userinfo, text)

    def password(match: re.Match[str]) -> str:
        _add(counts, "url_password", 1)
        return match.group(1) + "[REDACTED:url_password]"

    text = _PASSWORD.sub(password, text)
    text, found = _JWT.subn("[REDACTED:jwt]", text)
    _add(counts, "jwt", found)
    return text, counts


def add_counts(total: dict[str, int], extra: dict[str, int]) -> None:
    for key, value in extra.items():
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            total[key] = total.get(key, 0) + value


def format_redactions(counts: dict[str, int] | None) -> str:
    if not counts:
        return "none"
    parts = []
    for key in sorted(counts):
        value = counts[key]
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            parts.append(key + "=" + str(value))
    if not parts:
        return "none"
    return " ".join(parts)
