import shutil
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

from state import State

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SANDBOX = PROJECT_ROOT / "sandbox"
READ_TOOL = "read_text_file"


def _reason(exc: BaseException) -> str:
    # anyio task groups wrap failures in ExceptionGroup; show the innermost one.
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"


def _error(reason: str) -> dict:
    print(f"[MCP CLIENT] [ERROR] {reason}")
    return {"context": f"Error reading file: {reason}"}


async def mcp_client(state: State) -> dict:
    file_path = state.get("file_path")
    print(f"[MCP CLIENT] starting server to read: {file_path}")
    if file_path is None:
        return _error("no file path found in the request")

    # No client-side clamping: the server's allowed directory is the security boundary.
    absolute_path = str((PROJECT_ROOT / file_path).resolve())
    npx = shutil.which("npx")
    if npx is None:
        return _error("npx not found on PATH")

    params = StdioServerParameters(
        command=npx,
        args=["-y", "@modelcontextprotocol/server-filesystem", str(SANDBOX)],
    )
    try:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(READ_TOOL, {"path": absolute_path})
    except Exception as exc:
        return _error(_reason(exc))

    text = "\n".join(block.text for block in result.content if block.type == "text")
    # Tool failures come back inside the result with is_error set, not as exceptions.
    if result.is_error:
        return _error(text or "tool reported an error")
    print(f"[MCP CLIENT] read {len(text)} chars, preview: {text[:50]!r}")
    return {"context": text}
