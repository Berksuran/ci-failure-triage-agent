"""Run the CI triage graph for one GitHub Actions run."""

import argparse
import asyncio
import time

from dotenv import load_dotenv

load_dotenv()

from triage.graph import _reason, build_graph
from triage.mcp_session import open_github_session
from triage.notify.console import ConsoleNotifier
from triage.notify.slack import SlackNotifier
from triage.sources.github_actions import GitHubActionsSource, parse_github_run


def _trace_facts(update: dict) -> str:
    parts: list[str] = []
    event = update.get("event")
    if event is not None:
        attempts = event.attempts
        parts.append("passed_on_retry=" + str(attempts.passed_on_retry).lower())
        parts.append("attempts=" + ",".join(str(item) for item in attempts.attempts))
        parts.append("history_complete=" + str(attempts.history_complete).lower())
    if "final_label" in update:
        parts.append("final_label=" + str(update["final_label"]))
    if "decided_by" in update:
        parts.append("decided_by=" + str(update["decided_by"]))
    return " ".join(parts)


async def run_graph(run_ref: str, notifier, send: bool) -> None:
    app = build_graph()
    owner, repo, run_id = parse_github_run(run_ref)
    label = owner + "/" + repo + "/" + str(run_id)
    print("=" * 70)
    print("[INPUT] " + label)
    print("-" * 70)
    started = time.perf_counter()
    report = None
    notification = None
    async with open_github_session() as session:
        source = GitHubActionsSource(session)
        previous = time.perf_counter()
        print(f"[STEP] session ready (+{previous - started:.2f}s)")
        async for chunk in app.astream(
            {"run_ref": run_ref},
            context={"source": source, "notifier": notifier, "send": send},
            stream_mode="updates",
        ):
            for node_name, update in chunk.items():
                now = time.perf_counter()
                keys = ", ".join(update)
                facts = _trace_facts(update)
                suffix = " " + facts if facts else ""
                print(f"[STEP] {node_name} wrote {keys}{suffix} (+{now - previous:.2f}s)")
                previous = now
                if "report" in update:
                    report = update["report"]
                if "notification" in update:
                    notification = update["notification"]
    print("-" * 70)
    print(report or "(no report)")
    print("-" * 70)
    print("[NOTIFY]")
    print(notification or "(no notification)")
    print(f"[TOTAL] {time.perf_counter() - started:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="GitHub Actions run URL or owner/repo/run_id")
    parser.add_argument("--notify", choices=("console", "slack"), default="console")
    parser.add_argument("--send", action="store_true", help="Post to Slack. Without this flag, Slack is a dry-run.")
    args = parser.parse_args()
    parse_github_run(args.run)
    if args.notify == "slack":
        notifier = SlackNotifier()
    else:
        notifier = ConsoleNotifier()
    try:
        asyncio.run(run_graph(args.run, notifier, args.send))
    except SystemExit:
        raise
    except Exception as exc:
        print("[ERROR] " + _reason(exc))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
