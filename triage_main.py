"""Run the CI triage graph for one GitHub Actions run."""

import asyncio
import re
import sys
import time

from dotenv import load_dotenv

load_dotenv()

from triage.graph import _reason, build_graph
from triage.mcp_session import open_github_session
from triage.state import RunRef

_RUN_URL = re.compile(r"github\.com/([^/]+)/([^/]+)/actions/runs/(\d+)")
_RUN_SLUG = re.compile(r"^([^/\s]+)/([^/\s]+)/(\d+)$")


def parse_run(text: str) -> RunRef:
    stripped = text.strip().rstrip("/")
    match = _RUN_URL.search(stripped) or _RUN_SLUG.fullmatch(stripped)
    if match is None:
        raise SystemExit("Expected a run URL or owner/repo/run_id")
    owner, repo, run_id = match.group(1), match.group(2), int(match.group(3))
    return {"owner": owner, "repo": repo, "run_id": run_id}


async def run_graph(run_ref: RunRef) -> None:
    app = build_graph()
    label = run_ref["owner"] + "/" + run_ref["repo"] + "/" + str(run_ref["run_id"])
    print("=" * 70)
    print("[INPUT] " + label)
    print("-" * 70)
    started = time.perf_counter()
    report = None
    async with open_github_session() as session:
        # The handshake happens once. Later tool calls reuse this session.
        previous = time.perf_counter()
        print(f"[STEP] session ready (+{previous - started:.2f}s)")
        async for chunk in app.astream(
            {"run_ref": run_ref},
            context={"session": session},
            stream_mode="updates",
        ):
            for node_name, update in chunk.items():
                now = time.perf_counter()
                keys = ", ".join(update)
                print(f"[STEP] {node_name} wrote {keys} (+{now - previous:.2f}s)")
                previous = now
                if "report" in update:
                    report = update["report"]
    print("-" * 70)
    print(report or "(no report)")
    print(f"[TOTAL] {time.perf_counter() - started:.2f}s")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: uv run python triage_main.py <run URL or owner/repo/run_id>")
    run_ref = parse_run(sys.argv[1])
    try:
        asyncio.run(run_graph(run_ref))
    except SystemExit:
        raise
    except Exception as exc:
        print("[ERROR] " + _reason(exc))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
