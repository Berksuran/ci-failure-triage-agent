"""Platform-neutral triage message, a Slack message, and Block Kit.

The reason, the action, and the header are fixed templates. Key lines and a
model suggestion are untrusted: they cannot become a mention, a link, or a
tool. A key line is an inline code span, so underscores and asterisks stay
visible and do not format the message.

slack_send_message.message expects standard markdown (**bold**, _italic_,
`code`, links), not Slack mrkdwn, and one text element is limited to 5000
characters. Bold is used only around our own label and action. Log-derived
text stays plain. render_slack_blocks stays for a later webhook sink.
"""

import re
from dataclasses import dataclass

_MENTION = re.compile(
    r"<!(?:channel|here|everyone)(?:\^[^>|]+)?(?:\|[^>]*)?>"
    r"|<@[A-Z0-9]+(?:\|[^>]*)?>"
    r"|<!subteam\^[^>|]+(?:\|[^>]*)?>"
    r"|@(?:channel|here|everyone)\b",
    re.I,
)
_SLACK_LINK = re.compile(r"<https?://[^>|]+(?:\|[^>]*)?>", re.I)
_URL = re.compile(r"https?://\S+|www\.\S+|mirror\+file:\S+|file:\S+", re.I)
_MRKDWN = re.compile(r"[*_~`<>&|]")
_USER_ID = re.compile(r"\b[UW][A-Z0-9]{8,}\b")
_TIMESTAMP = re.compile(r"^(?:\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\s*)+")
_ANNOTATION = re.compile(r"^(?:##\[[^\]]+\]\s*)+")
_GENERIC = re.compile(r"^process completed with exit code \d+\.?$", re.I)
_AGGREGATOR = re.compile(r"all required jobs|alls-green|all checks passed", re.I)
_EVIDENCE_ERROR = re.compile(r"\berror\b", re.I)
_EVIDENCE_FAIL = re.compile(r"\b(?:FAILED|FAIL)\b")
_EVIDENCE_TEMPORARY = re.compile(r"temporary failure", re.I)
_APT = re.compile(r"(?:^|\s)E:")

KEY_LINE_LIMIT = 160
MAX_KEY_LINES = 3
BOT_PREFIX = "[CI triage bot]"
# The live slack_send_message description limits each text element to 5000
# characters. The cap is on the whole message so the header, the decision,
# and the run URL cannot be pushed over that limit by a long log excerpt.
MESSAGE_LIMIT = 5000

_DISPLAY = {"infra": "infra", "real_bug": "real bug", "flaky": "flaky"}
_REASONS = {
    ("infra", "d3", False): "This looks like an infrastructure failure, based on the D3 classifier.",
    ("infra", "d3", True): (
        "The same commit passed on retry, so a transient environment problem is likely."
    ),
    ("infra", "llm", False): "This looks like an infrastructure failure, based on the escalation model.",
    ("infra", "llm", True): (
        "The same commit passed on retry, so a transient environment problem is likely."
    ),
    ("real_bug", "d3", False): "This looks like a real bug in the change, based on the D3 classifier.",
    ("real_bug", "d3", True): "This looked like a real bug, but the same commit passed on retry.",
    ("real_bug", "llm", False): "This looks like a real bug in the change, based on the escalation model.",
    ("real_bug", "llm", True): "This looked like a real bug, but the same commit passed on retry.",
    ("flaky", "history rule", True): "The same commit failed and then passed on retry, so this is treated as flaky.",
    ("flaky", "history rule", False): "This is treated as flaky from the retry history.",
}
_ACTIONS = {
    "infra": "Re-run the job.",
    "flaky": "Re-run the job.",
    "real_bug": "Inspect the failing step.",
}
_REVIEW_ACTION = "Review manually."
_ENUM_LABELS = frozenset(("infra", "real_bug", "flaky"))


@dataclass(frozen=True)
class TriageMessage:
    final_label: str
    decided_by: str
    confidence: str
    run_url: str
    reason: str
    key_lines: tuple[str, ...]
    header: str
    action: str
    model_suggestion: str
    d3_line: str
    model_line: str
    disagreement: bool


def _plain_placeholders(text: str) -> str:
    """Mentions and links become placeholders. The rest of the line is kept."""
    cleaned = _MENTION.sub("[mention]", text)
    cleaned = _SLACK_LINK.sub("[link]", cleaned)
    cleaned = _URL.sub("[link]", cleaned)
    cleaned = _USER_ID.sub("[mention]", cleaned)
    return cleaned


def neutralize(text: str, limit: int) -> str:
    """Plain words for a header or a suggestion. Markdown characters are removed."""
    cleaned = _MRKDWN.sub(" ", _plain_placeholders(text))
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 3].rstrip() + "..."
    return cleaned


def neutralize_key_line(text: str, limit: int = KEY_LINE_LIMIT) -> str:
    """A log line safe to place inside one code span.

    Backticks are removed so the line cannot close the span. Underscores,
    asterisks, and "::" stay, because the span shows them as text.
    """
    cleaned = _plain_placeholders(text).replace("`", "")
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 3].rstrip() + "..."
    return cleaned


def render_key_line(line: str) -> str:
    """Inline code span. The line already has no backticks."""
    return "`" + line + "`"


def _strip_log_chrome(line: str) -> str:
    """Drop a leading timestamp and ##[error]-style annotation, repeatedly."""
    text = " ".join(line.replace("\ufeff", "").split())
    while text:
        updated = _ANNOTATION.sub("", _TIMESTAMP.sub("", text)).strip()
        if updated == text:
            return text
        text = updated
    return ""


def _is_evidence(text: str) -> bool:
    if _APT.search(text):
        return True
    if _EVIDENCE_ERROR.search(text):
        return True
    if "Traceback" in text or "traceback" in text:
        return True
    if _EVIDENCE_FAIL.search(text):
        return True
    if _EVIDENCE_TEMPORARY.search(text):
        return True
    if "shutdown signal" in text.lower():
        return True
    return False


def _aggregator(job: str) -> bool:
    return _AGGREGATOR.search(job) is not None


def _fold_targets(body: str) -> str:
    """Replace fetch targets so a long apt path cannot crowd out the error text."""
    collapsed = _SLACK_LINK.sub("[link]", body)
    return _URL.sub("[link]", collapsed)


_RESOLVE = re.compile(r"temporary failure resolving\s+\S+", re.I)
_LOG_LINE = re.compile(r"^(?:\d{4}-\d{2}-\d{2}T|##\[)")
# A line whose only failure signal is a zero count. "0 Error(s)" is not an error.
_ZERO_PHRASE = re.compile(
    r"(?:(?<!\d)0\s+error(?:\(s\)|s)?|no\s+errors?|(?<!\d)0\s+failed)(?!\w)",
    re.I,
)


def _signal_key(body: str) -> str:
    """Same resolver failure with a different prefix is one line."""
    match = _RESOLVE.search(body)
    if match:
        return match.group(0).casefold().strip("'\"")
    return body.casefold()


def _strong_evidence(text: str) -> bool:
    if _EVIDENCE_TEMPORARY.search(text):
        return True
    if "Traceback" in text or "traceback" in text:
        return True
    if re.search(r"\bFAILED\b", text):
        return True
    return "shutdown signal" in text.lower()


def _zero_only(body: str) -> bool:
    """True when the line only reports a zero error or failure count."""
    if _ZERO_PHRASE.search(body) is None:
        return False
    remainder = _ZERO_PHRASE.sub(" ", body)
    remainder = re.sub(r"\[[^\]]*\]", " ", remainder)
    remainder = " ".join(remainder.split())
    if not remainder:
        return True
    return not _is_evidence(remainder) and not _strong_evidence(remainder)


def _fill(chosen: list[str], pool: list[str], limit: int, *, from_end: bool) -> None:
    if len(chosen) >= limit or not pool:
        return
    kept = [line.split(": ", 1)[-1] for line in chosen]
    room = limit - len(chosen)
    ordered = pool if not from_end else list(reversed(pool))
    picked: list[str] = []
    for line in ordered:
        body = line.split(": ", 1)[-1]
        if any(body in item or item in body for item in kept):
            continue
        picked.append(line)
        kept.append(body)
        if len(picked) == room:
            break
    if from_end:
        picked.reverse()
    chosen.extend(picked)


def select_key_lines(job_logs: dict[str, str], limit: int = MAX_KEY_LINES) -> list[str]:
    """Up to `limit` lines: timeline errors, then ##[error], then other error lines.

    Aggregator jobs are skipped. Identical lines are kept once. A line that
    only reports zero errors is dropped. A generic exit line is used only when
    no error line remains. Job names are neutralized the same way as before.
    """
    buckets = {"timeline": [], "marker": [], "strong": [], "weak": [], "other": [], "generic": []}
    placed: dict[str, tuple[str, int]] = {}
    for job, text in job_logs.items():
        if _aggregator(job):
            continue
        in_timeline = False
        for raw in text.splitlines():
            stripped = raw.strip()
            if stripped == "[timeline errors]":
                in_timeline = True
                continue
            if in_timeline and (not stripped or _LOG_LINE.match(stripped)):
                in_timeline = False
            body = _fold_targets(_strip_log_chrome(raw))
            body = " ".join(body.split())
            if not body or not re.search(r"[A-Za-z]", body) or _zero_only(body):
                continue
            key = _signal_key(body)
            shown = neutralize_key_line(job, 120) + ": " + body
            if in_timeline:
                kind = "timeline"
            elif "##[error]" in raw:
                kind = "marker"
            elif _GENERIC.match(body):
                kind = "generic"
            elif _strong_evidence(body):
                kind = "strong"
            elif _is_evidence(body):
                kind = "weak"
            else:
                kind = "other"
            if key in placed:
                previous_kind, index = placed[key]
                previous = buckets[previous_kind][index]
                previous_body = previous.split(": ", 1)[-1]
                if len(body) > len(previous_body):
                    buckets[previous_kind][index] = shown
                continue
            buckets[kind].append(shown)
            placed[key] = (kind, len(buckets[kind]) - 1)
    chosen: list[str] = []
    _fill(chosen, buckets["timeline"], limit, from_end=False)
    _fill(chosen, buckets["marker"], limit, from_end=True)
    _fill(chosen, buckets["strong"], limit, from_end=True)
    _fill(chosen, buckets["weak"], limit, from_end=True)
    if chosen:
        return chosen
    return (buckets["other"] or buckets["generic"])[-limit:]


def attempt_phrase(attempts: list[int], passed_on_retry: bool) -> str:
    ordered = sorted({int(item) for item in attempts})
    if passed_on_retry and len(ordered) >= 2:
        return "attempt " + str(ordered[0]) + " failed, attempt " + str(ordered[-1]) + " passed"
    if len(ordered) == 1:
        return "attempt " + str(ordered[0]) + " failed"
    if len(ordered) >= 2:
        return "attempts " + ", ".join(str(item) for item in ordered) + " did not pass on retry"
    return "attempts unknown"


def _normalize_ws(text: str) -> str:
    return " ".join(text.replace("\ufeff", "").split())


def grounded_key_lines(model_lines: list[str], job_logs: dict[str, str], limit: int = MAX_KEY_LINES) -> list[str]:
    """Model lines that occur in the log. Whitespace is collapsed before the match."""
    haystack = _normalize_ws("\n".join(job_logs.values()))
    grounded: list[str] = []
    for line in model_lines:
        needle = _normalize_ws(line)
        if not needle or needle not in haystack:
            continue
        grounded.append(line)
        if len(grounded) == limit:
            break
    return grounded


def disagreement_sentence(model_label: str | None) -> str:
    """Fixed text. The leaned label is an enum value, never a string from the log."""
    lean = model_label if model_label in _ENUM_LABELS else "unknown"
    return "D3 and the escalation model disagree (the model leans " + lean + "). A human should check."


def reason_sentence(label: str | None, decided_by: str | None, passed_on_retry: bool) -> str:
    """One fixed sentence. It does not include a threshold or any log text."""
    key = (label or "", decided_by or "", bool(passed_on_retry))
    sentence = _REASONS.get(key)
    if sentence:
        return sentence
    shown = _DISPLAY.get(label or "", "unlabeled")
    return "This run was labeled " + shown + "."


def action_sentence(label: str | None, disagreement: bool) -> str:
    """Fixed action for the label. A disagreement asks for a person, not the log."""
    if disagreement:
        return _REVIEW_ACTION
    return _ACTIONS.get(label or "", "Review the run.")


def attribution_lines(
    d3_label: str | None,
    d3_confidence: float | None,
    model_label: str | None,
) -> tuple[str, str]:
    """D3 keeps its own confidence. The model line never receives that number."""
    d3_name = d3_label if d3_label in _DISPLAY else "n/a"
    d3_line = "D3: " + d3_name
    if d3_confidence is not None and d3_name != "n/a":
        d3_line += f" ({d3_confidence:.4f})"
    model_line = ""
    if model_label:
        model_name = model_label if model_label in _DISPLAY else "n/a"
        model_line = "model: " + model_name
    return d3_line, model_line


def _context_header(
    *,
    repo: str,
    workflow: str,
    ref: str,
    sha: str,
    run_id: str,
    attempts: list[int],
    passed_on_retry: bool,
) -> str:
    short_sha = sha[:7] if re.fullmatch(r"[0-9a-fA-F]{7,64}", sha or "") else "unknown"
    parts = [
        neutralize(repo, 80) or "repo unknown",
        neutralize(workflow, 60) or "workflow unknown",
        neutralize(ref, 60) or "branch unknown",
        short_sha,
        "run " + (neutralize(run_id, 20) or "unknown"),
        attempt_phrase(attempts, passed_on_retry),
    ]
    return " · ".join(parts)


def _bold_label(label: str) -> str:
    """Standard markdown bold for the MCP message field."""
    return "**" + _DISPLAY.get(label, "unknown") + "**"


def _mrkdwn_label(label: str) -> str:
    """Block Kit mrkdwn bold. The MCP message does not use this."""
    return "*" + _DISPLAY.get(label, "unknown") + "*"


def build_message(
    *,
    final_label: str | None,
    decided_by: str | None,
    d3_label: str | None,
    d3_confidence: float | None,
    model_label: str | None,
    disagreement: bool,
    run_url: str,
    passed_on_retry: bool,
    repo: str,
    workflow: str,
    ref: str,
    sha: str,
    run_id: str,
    attempts: list[int],
    job_logs: dict[str, str],
    model_suggestion: str,
    model_key_lines: list[str] | None = None,
) -> TriageMessage:
    """Assemble the notification from structured fields and neutralized external text."""
    label = final_label or ""
    chosen = grounded_key_lines(model_key_lines or [], job_logs)
    if not chosen:
        chosen = select_key_lines(job_logs)
    safe_lines = tuple(neutralize_key_line(line) for line in chosen if line.strip())
    suggestion = neutralize(model_suggestion, 200) if model_suggestion.strip() else ""
    rendered_confidence = "n/a" if d3_confidence is None else f"{d3_confidence:.4f}"
    safe_url = run_url if run_url.startswith("https://") and _MENTION.search(run_url) is None else ""
    d3_line, model_line = attribution_lines(d3_label, d3_confidence, model_label or None)
    return TriageMessage(
        final_label=label or "n/a",
        decided_by=decided_by or "n/a",
        confidence=rendered_confidence,
        run_url=safe_url,
        reason=disagreement_sentence(model_label) if disagreement else reason_sentence(label, decided_by, passed_on_retry),
        key_lines=safe_lines,
        header=_context_header(
            repo=repo,
            workflow=workflow,
            ref=ref,
            sha=sha,
            run_id=run_id,
            attempts=attempts,
            passed_on_retry=passed_on_retry,
        ),
        action=action_sentence(label, disagreement),
        model_suggestion=suggestion,
        d3_line=d3_line,
        model_line=model_line,
        disagreement=disagreement,
    )


def render_slack_message(message: TriageMessage) -> str:
    """One Slack message. Bold is only our template; each key line is a code span."""

    def assemble(lines: tuple[str, ...], suggestion: str) -> str:
        title = BOT_PREFIX + " " + _bold_label(message.final_label)
        if message.disagreement:
            title += " — uncertain, needs human review"
        parts = [
            title,
            message.header,
            "",
            message.d3_line,
        ]
        if message.model_line:
            parts.append(message.model_line)
        parts.extend(
            [
                "",
                message.reason,
                "",
                "**Action:** " + message.action,
            ]
        )
        if suggestion:
            parts.append("Model suggestion: " + suggestion)
        parts.append("")
        if not lines:
            parts.append("Key lines: (none)")
        else:
            parts.append("Key lines:")
            for index, line in enumerate(lines, start=1):
                parts.append(str(index) + ". " + render_key_line(line))
        parts.append("")
        parts.append(message.run_url or "n/a")
        return "\n".join(parts)

    lines = message.key_lines
    suggestion = message.model_suggestion
    text = assemble(lines, suggestion)
    while len(text) > MESSAGE_LIMIT and lines:
        lines = lines[:-1]
        text = assemble(lines, suggestion)
    if len(text) > MESSAGE_LIMIT:
        return text[: MESSAGE_LIMIT - 3].rstrip() + "..."
    return text


def render_text(message: TriageMessage) -> str:
    return render_slack_message(message)


def render_slack_blocks(message: TriageMessage) -> list[dict]:
    """Block Kit for a later webhook. Key lines and the suggestion stay plain_text."""
    title = BOT_PREFIX + " " + _mrkdwn_label(message.final_label)
    if message.disagreement:
        title += " — uncertain, needs human review"
    summary = title + "\n" + message.header + "\n" + message.d3_line
    if message.model_line:
        summary += "\n" + message.model_line
    summary += "\n" + message.reason
    key_text = "\n".join(
        str(index) + ". " + line for index, line in enumerate(message.key_lines, start=1)
    ) or "(none)"
    blocks = [
        {"type": "section", "text": {"type": "mrkdwn", "text": summary}},
        {"type": "section", "text": {"type": "mrkdwn", "text": "*Action:* " + message.action}},
    ]
    if message.model_suggestion:
        blocks.append(
            {
                "type": "section",
                "text": {"type": "plain_text", "text": "Model suggestion: " + message.model_suggestion},
            }
        )
    blocks.append({"type": "section", "text": {"type": "plain_text", "text": "Key lines:\n" + key_text}})
    blocks.append(
        {"type": "section", "text": {"type": "mrkdwn", "text": message.run_url or "n/a"}},
    )
    return blocks


def render_preview(message: TriageMessage) -> str:
    import json

    return render_text(message) + "\n\nSlack blocks:\n" + json.dumps(render_slack_blocks(message), indent=2)
