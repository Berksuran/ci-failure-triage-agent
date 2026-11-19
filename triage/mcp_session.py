"""One GitHub MCP session for the whole process.

Stage 5 spent about 14 seconds on every file read because each call started a
new npx process and a new handshake. Opening the session once, then handing
that same object to every node, pays for initialize a single time.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import dotenv_values
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"

# Default toolset has no Actions tools. /readonly drops the workflow trigger.
ACTIONS_URL = "https://api.githubcopilot.com/mcp/x/actions/readonly"
REQUIRED_TOOLS = ("actions_list", "actions_get", "get_job_logs")


def token_from_dotenv() -> str:
    """GITHUB_TOKEN as written in .env. That file is the only credential source."""
    raw = dotenv_values(ENV_PATH).get("GITHUB_TOKEN")
    token = raw.strip() if isinstance(raw, str) else ""
    if not token:
        raise SystemExit("GITHUB_TOKEN is missing in .env. Add it there and run again.")
    return token


@asynccontextmanager
async def open_github_session() -> AsyncIterator[ClientSession]:
    token = token_from_dotenv()
    headers = {"Authorization": "Bearer " + token}
    http_client = create_mcp_http_client(headers=headers)
    async with http_client:
        async with streamable_http_client(ACTIONS_URL, http_client=http_client) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                # list_tools once so later calls can mirror owner/repo headers,
                # and so a missing Actions toolset fails before the graph runs.
                listed = await session.list_tools()
                names = {tool.name for tool in listed.tools}
                missing = [name for name in REQUIRED_TOOLS if name not in names]
                if missing:
                    raise SystemExit("GitHub MCP session is missing tools: " + ", ".join(missing))
                yield session
