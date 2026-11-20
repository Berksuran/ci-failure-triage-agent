"""Slack sink for the hosted MCP server at mcp.slack.com.

list_tools named the send tool slack_send_message. This sink may call that
name and no other, including slack_schedule_message and
slack_send_message_draft. Arguments are the whitelist below. Dry-run does
not connect and does not send.
"""

import json
import re
from pathlib import Path

from dotenv import dotenv_values
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from triage.notify.message import TriageMessage, render_slack_message

ROOT = Path(__file__).resolve().parent.parent.parent
ENV_PATH = ROOT / ".env"
SLACK_MCP_URL = "https://mcp.slack.com/mcp"
ALLOWED_TOOL = "slack_send_message"
# channel_id is the destination, message is our text, and unfurl_app_links
# stays false so a URL cannot expand into an app preview. thread_ts would
# reply in a thread, reply_broadcast would also post to the channel, and
# draft_id would delete a draft. A follow-up is a separate message, so
# thread_ts stays off this list. Any key outside the whitelist is rejected
# before a call, and log text cannot add one.
ARGUMENT_WHITELIST = frozenset(("channel_id", "message", "unfurl_app_links"))
_SECRET = re.compile(r"\bxox[baprs]-[A-Za-z0-9-]+\b|(Bearer\s+)\S+", re.I)
_MESSAGE_TS = re.compile(r"^\d+\.\d+$")


def _redact(text: str) -> str:
    return _SECRET.sub("[redacted]", text)[:500]


def _env_value(name: str) -> str:
    raw = dotenv_values(ENV_PATH).get(name)
    return raw.strip() if isinstance(raw, str) else ""


def _channel_id() -> str:
    """SLACK_CHANNEL_ID from .env. No other variable is read."""
    channel = _env_value("SLACK_CHANNEL_ID")
    if not channel:
        raise RuntimeError("SLACK_CHANNEL_ID is missing in .env.")
    return channel


def _user_token() -> str:
    """SLACK_USER_TOKEN from .env. A bot token is refused, and nothing else is tried."""
    token = _env_value("SLACK_USER_TOKEN")
    if not token:
        raise RuntimeError("SLACK_USER_TOKEN is missing in .env.")
    if not token.startswith("xoxp-"):
        raise RuntimeError(
            "SLACK_USER_TOKEN is not a user token. The hosted Slack MCP server "
            "requires an xoxp user token with the user scope chat:write. "
            "No other token will be used."
        )
    return token


def reject_extra_keys(arguments: dict) -> None:
    """Fail if a key would widen the post beyond one channel message."""
    extra = sorted(key for key in arguments if key not in ARGUMENT_WHITELIST)
    if extra:
        raise RuntimeError(
            "Rejected Slack arguments outside the whitelist "
            "(channel_id, message, unfurl_app_links): " + ", ".join(extra)
        )


def build_arguments(message_text: str, channel_id: str) -> dict:
    arguments = {
        "channel_id": channel_id,
        "message": message_text,
        "unfurl_app_links": False,
    }
    reject_extra_keys(arguments)
    return arguments


def mask_channel(channel_id: str) -> str:
    head = channel_id[:3]
    return head + "..." if len(channel_id) > 3 else head


class _Allowlist:
    def __init__(self) -> None:
        self.allowed = frozenset((ALLOWED_TOOL,))

    def check(self, tool_name: str) -> None:
        if tool_name not in self.allowed:
            raise RuntimeError("Rejected Slack tool that is not slack_send_message: " + tool_name)


def _input_schema(tool) -> dict:
    schema = getattr(tool, "input_schema", None)
    if schema is None:
        schema = getattr(tool, "inputSchema", None)
    return schema or {}


def _argument_text(arguments: dict) -> str:
    printable = {
        "channel_id": mask_channel(str(arguments["channel_id"])),
        "message": arguments["message"],
        "unfurl_app_links": arguments["unfurl_app_links"],
    }
    reject_extra_keys(printable)
    return "tool: " + ALLOWED_TOOL + "\narguments:\n" + json.dumps(printable, indent=2, ensure_ascii=False)


def _valid_message_ts(value: object) -> str:
    if isinstance(value, str) and _MESSAGE_TS.fullmatch(value):
        return value
    return ""


def parse_message_ts(text: str) -> str:
    """Read message_ts from a JSON object. Prose and other fields are ignored."""
    if not text:
        return ""
    candidates = [text.strip()]
    candidates.extend(line.strip() for line in text.splitlines())
    for candidate in candidates:
        if not candidate.startswith("{"):
            continue
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            found = _valid_message_ts(payload.get("message_ts"))
            if found:
                return found
    return ""


def message_ts_from_result(result) -> str:
    """Strict JSON only. A timestamp written as ordinary text is not accepted."""
    chunks: list[str] = []
    for block in result.content or []:
        text = getattr(block, "text", "") or ""
        if text.strip():
            chunks.append(text.strip())
    structured = getattr(result, "structuredContent", None)
    if structured is None:
        structured = getattr(result, "structured_content", None)
    found = ""
    for text in chunks:
        found = parse_message_ts(text)
        if found:
            return found
    if isinstance(structured, dict):
        return _valid_message_ts(structured.get("message_ts"))
    if isinstance(structured, str):
        return parse_message_ts(structured)
    return ""


def _receipt(result) -> str:
    """Id or timestamp from the tool result. Secrets are redacted."""
    chunks: list[str] = []
    for block in result.content or []:
        text = getattr(block, "text", "") or ""
        if text:
            chunks.append(text)
    structured = getattr(result, "structuredContent", None)
    if structured is None:
        structured = getattr(result, "structured_content", None)
    if structured:
        chunks.append(json.dumps(structured, default=str))
    body = " ".join(chunks).strip()
    return _redact(body)[:400]


async def deliver_message(message_text: str, *, send: bool) -> str:
    """Post one whitelist-built message. Dry-run returns the preview and does not connect."""
    arguments = build_arguments(message_text, _channel_id())
    preview = _argument_text(arguments)
    if not send:
        return "DRY-RUN, nothing sent\n" + preview
    receipt = await _post(arguments)
    sent = "SENT via " + ALLOWED_TOOL
    if receipt:
        sent += "\n" + receipt
    return sent


class SlackNotifier:
    async def notify(self, message: TriageMessage, *, send: bool) -> str:
        return await deliver_message(render_slack_message(message), send=send)

    async def post_text(self, message_text: str, *, send: bool) -> str:
        """Short follow-up. The text is a fixed template, and the whitelist is unchanged."""
        return await deliver_message(message_text, send=send)


async def _post(arguments: dict) -> str:
    reject_extra_keys(arguments)
    token = _user_token()
    headers = {"Authorization": "Bearer " + token}
    http_client = create_mcp_http_client(headers=headers)
    allow = _Allowlist()
    allow.check(ALLOWED_TOOL)
    try:
        async with http_client:
            async with streamable_http_client(SLACK_MCP_URL, http_client=http_client) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    found = None
                    for tool in listed.tools:
                        if tool.name == ALLOWED_TOOL:
                            found = tool
                    if found is None:
                        names = ", ".join(tool.name for tool in listed.tools) or "(none)"
                        raise RuntimeError("slack_send_message was not listed. Tools: " + names)
                    allow.check(found.name)
                    required = _input_schema(found).get("required") or []
                    missing = [name for name in required if name not in arguments]
                    if missing:
                        raise RuntimeError(
                            "slack_send_message requires arguments this sink will not set: "
                            + ", ".join(missing)
                        )
                    result = await session.call_tool(ALLOWED_TOOL, arguments, read_timeout_seconds=60)
    except Exception as exc:
        raise RuntimeError(_redact(type(exc).__name__ + ": " + str(exc))) from exc
    if getattr(result, "is_error", False):
        body = " ".join(getattr(block, "text", "") or "" for block in (result.content or []))
        raise RuntimeError("Slack send failed: " + _redact(body or "tool reported an error"))
    receipt = _receipt(result)
    ts = message_ts_from_result(result)
    if ts:
        receipt = (receipt + "\n" if receipt else "") + json.dumps({"message_ts": ts})
    return receipt
