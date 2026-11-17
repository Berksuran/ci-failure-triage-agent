"""Throwaway probe for the hosted GitHub MCP server.

Initializes a read-only session, lists Actions-related tools, and fetches
failed-job logs for one public run. Never prints the token or signed URLs.
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from mcp import ClientSession, types
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULT_URL = "https://api.githubcopilot.com/mcp/readonly"
ACTIONS_URL = "https://api.githubcopilot.com/mcp/x/actions/readonly"
OWNER = "astral-sh"
REPO = "uv"
RUN_ID = 43053158244
INTERESTING = ("action", "workflow", "job", "log", "run", "artifact")
URL_RE = re.compile(r"https?://\S+")
SECRET_RE = re.compile(r"\b(?:gho|ghp|ghu|ghs|github_pat)_[A-Za-z0-9_]+\b")


def redact(text: str) -> str:
    text = SECRET_RE.sub("[redacted]", text)
    return URL_RE.sub("[url]", text)


def interesting(name: str) -> bool:
    lowered = name.lower()
    return any(word in lowered for word in INTERESTING)


def shrink(value, limit: int = 200):
    """Replace long strings so a tool payload can be printed without the log body."""
    if isinstance(value, str):
        cleaned = redact(value)
        return {
            "type": "str",
            "chars": len(value),
            "lines": value.count("\n") + (1 if value else 0),
            "head": cleaned[:limit],
        }
    if isinstance(value, list):
        return [shrink(item, limit) for item in value[:20]]
    if isinstance(value, dict):
        return {str(key): shrink(item, limit) for key, item in value.items()}
    return value


async def list_all_tools(session: ClientSession):
    tools = []
    cursor = None
    while True:
        params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
        result = await session.list_tools(params=params)
        tools.extend(result.tools)
        cursor = result.next_cursor
        if not cursor:
            return tools


async def probe_tools(url: str, token: str) -> list:
    print(f"\n== {url}")
    http_client = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
    async with http_client:
        async with streamable_http_client(url, http_client=http_client) as (read, write):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                info = init.server_info
                print(f"server: {info.name} {info.version}")
                print(f"protocol: {init.protocol_version}")
                tools = await list_all_tools(session)
                print(f"tool count: {len(tools)}")
                print("names:", ", ".join(tool.name for tool in tools))
                matched = [tool for tool in tools if interesting(tool.name)]
                print(f"actions-related: {len(matched)}")
                for tool in matched:
                    print(f"\n{tool.name}")
                    if tool.description:
                        print(redact(tool.description)[:500])
                    print(json.dumps(tool.input_schema, indent=2)[:4000])
                return tools


def result_text(result) -> str:
    return "\n".join(getattr(block, "text", "") or "" for block in (result.content or []))


def print_result(label: str, result) -> None:
    text = result_text(result)
    print(f"\n-- {label}")
    print(f"is_error: {result.is_error}")
    print(f"content blocks: {len(result.content or [])} chars: {len(text)}")
    parsed = None
    try:
        parsed = json.loads(text) if text else None
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        print(json.dumps(shrink(parsed), indent=2)[:8000])
    else:
        print(json.dumps(shrink(text), indent=2)[:2000])
    if result.structured_content is not None:
        print("structured:")
        print(json.dumps(shrink(result.structured_content), indent=2)[:4000])


async def probe_logs(token: str) -> None:
    print(f"\n== logs for {OWNER}/{REPO} run {RUN_ID}")
    http_client = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
    async with http_client:
        async with streamable_http_client(ACTIONS_URL, http_client=http_client) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.call_tool(
                    "actions_list",
                    {
                        "method": "list_workflow_jobs",
                        "owner": OWNER,
                        "repo": REPO,
                        "resource_id": str(RUN_ID),
                        "perPage": 100,
                        "workflow_jobs_filter": {"filter": "all"},
                    },
                    read_timeout_seconds=60,
                )
                payload = json.loads(result_text(listed))
                jobs_value = payload.get("jobs") if isinstance(payload, dict) else None
                print(f"list_workflow_jobs is_error={listed.is_error} jobs_type={type(jobs_value).__name__}")
                if isinstance(jobs_value, dict):
                    print(f"jobs keys: {list(jobs_value)[:20]}")
                jobs = jobs_value if isinstance(jobs_value, list) else []
                if isinstance(jobs_value, dict):
                    nested = jobs_value.get("jobs")
                    jobs = nested if isinstance(nested, list) else []
                print(f"job entries: {len(jobs)}")
                if jobs and isinstance(jobs[0], dict):
                    print(f"job keys: {list(jobs[0])}")
                failed = []
                for job in jobs:
                    if not isinstance(job, dict):
                        continue
                    print(
                        f"  job id={job.get('id')} conclusion={job.get('conclusion')} "
                        f"attempt={job.get('run_attempt')} name={job.get('name')}"
                    )
                    if job.get("conclusion") == "failure":
                        failed.append(job)
                if not failed:
                    print("no job with conclusion=failure in this listing")
                    print_result("failed_only", await session.call_tool(
                        "get_job_logs",
                        {
                            "owner": OWNER,
                            "repo": REPO,
                            "run_id": RUN_ID,
                            "failed_only": True,
                            "return_content": True,
                        },
                        read_timeout_seconds=60,
                    ))
                    return
                job_id = failed[0]["id"]
                print(f"fetching logs for failed job {job_id}")
                url_result = await session.call_tool(
                    "get_job_logs",
                    {"owner": OWNER, "repo": REPO, "job_id": job_id, "return_content": False},
                    read_timeout_seconds=60,
                )
                print_result("return_content=false", url_result)
                content_result = await session.call_tool(
                    "get_job_logs",
                    {
                        "owner": OWNER,
                        "repo": REPO,
                        "job_id": job_id,
                        "return_content": True,
                        "tail_lines": 500,
                    },
                    read_timeout_seconds=120,
                )
                print_result("return_content=true tail_lines=500", content_result)


async def main() -> None:
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise SystemExit("GITHUB_TOKEN is not set. Add it to .env; this probe will not print it.")
    print("GITHUB_TOKEN: set")
    if "--logs-only" not in sys.argv:
        await probe_tools(DEFAULT_URL, token)
        await probe_tools(ACTIONS_URL, token)
    await probe_logs(token)
    raw = ROOT / "data" / "raw" / "astral-sh__uv__43053158244.txt"
    if raw.exists():
        data = raw.read_bytes()
        print(f"\nlocal raw file: {raw.name} bytes={len(data)} lines={data.count(bchr(10))}")
    else:
        print("\nlocal raw file: absent")


def bchr(value: int) -> bytes:
    return bytes([value])


if __name__ == "__main__":
    asyncio.run(main())
