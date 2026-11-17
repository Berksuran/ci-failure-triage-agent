import asyncio
import json
import shutil
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

SANDBOX = Path("sandbox").resolve()


async def main() -> None:
    npx = shutil.which("npx")
    if npx is None:
        raise SystemExit("npx not found on PATH")
    print(f"npx: {npx}")
    print(f"allowed directory: {SANDBOX}")

    params = StdioServerParameters(
        command=npx,
        args=["-y", "@modelcontextprotocol/server-filesystem", str(SANDBOX)],
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            print(f"server: {init.server_info.name} {init.server_info.version}")

            tools = (await session.list_tools()).tools
            print("tools:", [tool.name for tool in tools])
            for tool in tools:
                if "read" in tool.name and "file" in tool.name:
                    print(f"\n{tool.name}: {tool.description}")
                    print(json.dumps(tool.input_schema, indent=2))


asyncio.run(main())
