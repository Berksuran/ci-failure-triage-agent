"""Run the CI triage graph for one GitHub Actions or Azure Pipelines run."""

import argparse
import asyncio
import time

from dotenv import load_dotenv

load_dotenv()

from triage.graph import _reason, build_graph
from triage.tracing import flush_tracing, format_trace, note_root, shutdown_tracing, tracing_line, triage_trace
from triage.mcp_session import open_github_session
from triage.notify.console import ConsoleNotifier
from triage.notify.slack import SlackNotifier
from triage.sources.azure_pipelines import AzurePipelinesSource, open_azure_client, parse_azure_run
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


def reject_for_source(source: str, run: str) -> None:
    """A GitHub URL is not an Azure build, and a dev.azure.com URL is not a GitHub run."""
    lowered = run.lower()
    if source == "github" and "dev.azure.com" in lowered:
        raise SystemExit("An Azure DevOps URL cannot be used with --source github")
    if source == "azure" and "github.com" in lowered:
        raise SystemExit("A GitHub URL cannot be used with --source azure")


async def run_graph(run_ref: str, label: str, notifier, send: bool, source) -> None:
    app = build_graph()
    print("=" * 70)
    print("[INPUT] " + label)
    print("-" * 70)
    started = time.perf_counter()
    report = None
    notification = None
    previous = time.perf_counter()
    trace_id = ""
    timings: list = []
    print(f"[STEP] source ready (+{previous - started:.2f}s)")
    try:
        with triage_trace(run_ref) as (root, trace_id, timings):
            async for chunk in app.astream(
                {"run_ref": run_ref},
                context={"source": source, "notifier": notifier, "send": send},
                stream_mode="updates",
            ):
                for node_name, update in chunk.items():
                    note_root(root, update)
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
        traced = format_trace(trace_id, timings)
        if traced:
            print(traced)
    finally:
        flush_tracing()
    print("-" * 70)
    print(report or "(no report)")
    print("-" * 70)
    print("[NOTIFY]")
    print(notification or "(no notification)")
    print(f"[TOTAL] {time.perf_counter() - started:.2f}s")


async def _open_and_run(args, label: str, notifier) -> None:
    if args.source == "azure":
        async with open_azure_client() as client:
            await run_graph(args.run, label, notifier, args.send, AzurePipelinesSource(client))
        return
    async with open_github_session() as session:
        await run_graph(args.run, label, notifier, args.send, GitHubActionsSource(session))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="GitHub run URL or owner/repo/run_id, or with --source azure an org/project/build_id")
    parser.add_argument("--source", choices=("github", "azure"), default="github")
    parser.add_argument("--notify", choices=("console", "slack"), default="console")
    parser.add_argument("--send", action="store_true", help="Post to Slack. Without this flag, Slack is a dry-run.")
    args = parser.parse_args()
    print(tracing_line(), flush=True)
    reject_for_source(args.source, args.run)
    if args.source == "azure":
        org, project, build_id = parse_azure_run(args.run)
        label = org + "/" + project + "/" + str(build_id)
    else:
        owner, repo, run_id = parse_github_run(args.run)
        label = owner + "/" + repo + "/" + str(run_id)
    if args.notify == "slack":
        notifier = SlackNotifier()
    else:
        notifier = ConsoleNotifier()
    try:
        asyncio.run(_open_and_run(args, label, notifier))
    except SystemExit:
        raise
    except Exception as exc:
        print("[ERROR] " + _reason(exc))
        raise SystemExit(1) from exc
    finally:
        shutdown_tracing()


if __name__ == "__main__":
    main()
