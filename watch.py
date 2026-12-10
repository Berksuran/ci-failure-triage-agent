"""Poll GitHub Actions and triage new failed runs.

Polling is the first trigger because this process has no public webhook
endpoint. The same SQLite key makes a restart skip a run that was already
handled. Dry-run is the default, and --send uses a different state file.

The graph is unchanged. It is called with owner, repo, and run id only.
"""

import argparse
import asyncio
import os
import re
import signal
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

from triage.events import AttemptInfo
from triage.graph import build_graph
from triage.tracing import flush_tracing, format_trace, note_root, shutdown_tracing, tracing_line, triage_trace
from triage.mcp_session import open_github_session
from triage.notify.slack import SlackNotifier, parse_message_ts
from triage.sources.azure_pipelines import (
    AzurePipelinesSource,
    _HISTORY_NOTE,
    open_azure_client,
)
from triage.sources.github_actions import GitHubActionsSource, parse_github_run
from watcher.poller import ObservedRun, PollError, list_azure_completed_runs, list_completed_runs
from watcher.state import Store, as_utc, iso

MESSAGE_CAP = 10
ESCALATION_CAP = 6
POLL_LIMIT = 5
MAX_RETRIES = 3
DEFAULT_GRACE = 300.0
DEFAULT_INTERVAL = 60.0
LEASE_SECONDS = 1800.0
LABELS = frozenset(("infra", "real_bug", "flaky"))
FAILURES = frozenset(("failure", "timed_out"))
TERMINAL = frozenset(("notified", "failed", "skipped"))
_SLUG = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_RUN_ID = re.compile(r"^[0-9]+$")
_SECRET = re.compile(
    r"\bxox[baprs]-[A-Za-z0-9-]+\b|(Bearer\s+)\S+|\b(?:gho|ghp|ghu|ghs|github_pat)_[A-Za-z0-9_]+\b",
    re.I,
)


class StreamDropped(Exception):
    """The GitHub session died. The loop opens another one."""


@dataclass
class Outcome:
    ok: bool
    label: str = ""
    decided_by: str = ""
    delivered: bool = False
    used_llm: bool = False
    error: str = ""
    detail: str = ""


def redact(text: str) -> str:
    return _SECRET.sub("[redacted]", text)[:300]


def format_line(now: datetime, repo: str, run_id: str, attempt: int, action: str, reason: str = "") -> str:
    stamp = as_utc(now).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"{stamp} {repo} {run_id} {attempt} {action}"
    if reason:
        return line + " " + reason
    return line


def split_slug(slug: str) -> tuple[str, str]:
    if _SLUG.fullmatch(slug) is None:
        raise SystemExit("Expected --repo as owner/repo")
    owner, name = slug.split("/", 1)
    return owner, name


def followup_message(slug: str, run_id: str, attempt: int, conclusion: str, *, passed_on_retry: bool = False) -> str:
    """Fixed sentences only. The label word is not taken from a log or a GitHub field."""
    if _SLUG.fullmatch(slug) is None or _RUN_ID.fullmatch(run_id) is None:
        raise ValueError("follow-up identifiers were rejected")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 2 or attempt > 1000:
        raise ValueError("follow-up attempt was rejected")
    if conclusion in FAILURES:
        sentence = "Follow-up: attempt " + str(attempt) + " failed again, see the earlier message"
        return "[CI triage bot]\n" + sentence + "\nrepo: " + slug + "\nrun: " + run_id
    if conclusion != "success":
        raise ValueError("follow-up conclusion was rejected")
    link = "https://github.com/" + slug + "/actions/runs/" + run_id
    if passed_on_retry:
        lines = [
            "[CI triage bot]",
            "Update: the same commit passed on retry, so this is now classified as flaky. The earlier verdict is superseded.",
            "repo: " + slug,
            "run: " + link,
            "Action: No code change needed; re-run if it fails again.",
        ]
        return "\n".join(lines)
    lines = [
        "[CI triage bot]",
        "attempt " + str(attempt) + " passed; the earlier verdict may have been a transient failure.",
        "repo: " + slug,
        "run: " + link,
    ]
    return "\n".join(lines)


def _session_broken(text: str) -> bool:
    lowered = text.lower()
    marks = ("closed", "disconnect", "broken pipe", "stream", "goaway", "remoteprotocol")
    return any(mark in lowered for mark in marks)


def _save(store: Store, run: ObservedRun, now: datetime, **fields) -> None:
    store.save(
        repo=run.slug,
        run_id=run.run_id,
        attempt=run.attempt,
        conclusion=run.conclusion,
        github_created_at=iso(run.created_at),
        github_updated_at=iso(run.updated_at),
        now=now,
        **fields,
    )


def _grace_remaining(run: ObservedRun, now: datetime, grace: float) -> float:
    deadline = run.updated_at + timedelta(seconds=grace)
    return (deadline - as_utc(now)).total_seconds()


async def triage_run(session, notifier, send: bool, owner: str, name: str, run_id: str) -> Outcome:
    """Run the existing graph. The only run data passed in is owner/repo/run_id."""
    if _SLUG.fullmatch(owner + "/" + name) is None or _RUN_ID.fullmatch(run_id) is None:
        return Outcome(ok=False, error="run identity was rejected")
    run_ref = owner + "/" + name + "/" + run_id
    parse_github_run(run_ref)
    app = build_graph()
    return await _consume(app, run_ref, GitHubActionsSource(session), notifier, send)


async def _consume(app, run_ref: str, source, notifier, send: bool) -> Outcome:
    label = ""
    decided_by = ""
    notification = ""
    error = ""
    used_llm = False
    try:
        with triage_trace(run_ref) as (root, trace_id, timings):
            async for chunk in app.astream(
                {"run_ref": run_ref},
                context={"source": source, "notifier": notifier, "send": send},
                stream_mode="updates",
            ):
                for node_name, update in chunk.items():
                    note_root(root, update)
                    if node_name == "escalate":
                        used_llm = True
                    if update.get("final_label"):
                        label = str(update["final_label"])
                    if update.get("decided_by"):
                        decided_by = str(update["decided_by"])
                    if update.get("notification"):
                        notification = str(update["notification"])
                    if update.get("error"):
                        error = str(update["error"])
        traced = format_trace(trace_id, timings)
        if traced:
            print(traced, flush=True)
    except Exception as exc:
        return Outcome(ok=False, used_llm=used_llm, error=redact(type(exc).__name__ + ": " + str(exc)))
    finally:
        flush_tracing()
    delivered = bool(notification) and not notification.startswith("NOT SENT")
    ok = delivered and label in LABELS
    if not ok and not error:
        error = "triage did not produce a message"
    return Outcome(
        ok=ok,
        label=label,
        decided_by=decided_by,
        delivered=delivered,
        used_llm=used_llm,
        error=redact(error),
        detail=notification,
    )


async def triage_azure_run(client, notifier, send: bool, org: str, project: str, build_id: str) -> Outcome:
    """Same graph as GitHub. The run reference is org/project/build_id and no token is sent."""
    if _SLUG.fullmatch(org + "/" + project) is None or _RUN_ID.fullmatch(build_id) is None:
        return Outcome(ok=False, error="run identity was rejected")
    run_ref = org + "/" + project + "/" + build_id
    app = build_graph()
    return await _consume(app, run_ref, AzurePipelinesSource(client), notifier, send)


async def process_poll(
    store: Store,
    runs: list[ObservedRun],
    triage,
    deliver,
    *,
    now: datetime,
    grace: float,
    send: bool,
    emit,
    poll_limit: int = POLL_LIMIT,
    message_cap: int = MESSAGE_CAP,
    escalation_cap: int = ESCALATION_CAP,
    max_retries: int = MAX_RETRIES,
    history=None,
) -> None:
    """Handle one poll. Already finished rows stay quiet so a restart does not repeat them."""
    now = as_utc(now)
    waiting: list[ObservedRun] = []
    for run in sorted(runs, key=lambda item: (item.created_at, item.run_id, item.attempt)):
        if run.created_at < store.cutoff:
            continue
        row = store.get(run.slug, run.run_id, run.attempt)
        if row is not None and row.status in TERMINAL:
            continue
        waiting.append(run)
    chosen = waiting[:poll_limit]
    for run in waiting[poll_limit:]:
        emit(format_line(now, run.slug, run.run_id, run.attempt, "skip", "poll cap " + str(poll_limit)))
    for run in chosen:
        await _handle(
            store,
            run,
            triage,
            deliver,
            now=now,
            grace=grace,
            send=send,
            emit=emit,
            message_cap=message_cap,
            escalation_cap=escalation_cap,
            max_retries=max_retries,
            history=history,
        )


async def _handle(
    store: Store,
    run: ObservedRun,
    triage,
    deliver,
    *,
    now: datetime,
    grace: float,
    send: bool,
    emit,
    message_cap: int,
    escalation_cap: int,
    max_retries: int,
    history,
) -> None:
    row = store.get(run.slug, run.run_id, run.attempt)
    if row is not None and row.status == "triaged":
        _finish_recorded(store, run, row.label, row.decided_by, now, send, emit, slack_ts=row.slack_ts)
        return
    if run.conclusion == "success" and run.attempt == 1:
        _save(store, run, now, status="skipped", last_error="green")
        emit(format_line(now, run.slug, run.run_id, run.attempt, "skip", "green"))
        return
    if run.conclusion not in FAILURES and run.conclusion != "success":
        reason = "conclusion " + (run.conclusion or "missing")
        _save(store, run, now, status="skipped", last_error=reason)
        emit(format_line(now, run.slug, run.run_id, run.attempt, "skip", reason))
        return

    if run.attempt > 1 and store.earlier_notified(run.slug, run.run_id, run.attempt):
        await _followup(
            store,
            run,
            deliver,
            history,
            now=now,
            send=send,
            emit=emit,
            message_cap=message_cap,
            max_retries=max_retries,
        )
        return
    if run.attempt > 1:
        for previous in store.supersede_seen(run.slug, run.run_id, run.attempt, now):
            emit(
                format_line(
                    now,
                    run.slug,
                    run.run_id,
                    previous,
                    "skip",
                    "superseded by attempt " + str(run.attempt),
                )
            )
    if run.conclusion == "success":
        await _triage(
            store,
            run,
            triage,
            now=now,
            send=send,
            emit=emit,
            message_cap=message_cap,
            escalation_cap=escalation_cap,
            max_retries=max_retries,
        )
        return

    remaining = _grace_remaining(run, now, grace)
    if remaining > 0:
        retry_count = 0 if row is None else row.retry_count
        _save(store, run, now, status="seen", retry_count=retry_count, last_error="grace")
        emit(
            format_line(
                now,
                run.slug,
                run.run_id,
                run.attempt,
                "skip",
                "grace " + str(int(remaining)) + "s remaining",
            )
        )
        return
    await _triage(
        store,
        run,
        triage,
        now=now,
        send=send,
        emit=emit,
        message_cap=message_cap,
        escalation_cap=escalation_cap,
        max_retries=max_retries,
    )


def _finish_recorded(
    store: Store,
    run: ObservedRun,
    label: str,
    decided_by: str,
    now: datetime,
    send: bool,
    emit,
    slack_ts: str = "",
) -> None:
    """A crash left the label stored after the graph had already posted. Do not post again."""
    store.record("message", now)
    _save(
        store,
        run,
        now,
        status="notified",
        label=label,
        decided_by=decided_by,
        notified_at=iso(now),
        slack_ts=slack_ts,
    )
    action = "sent" if send else "dry-run"
    emit(format_line(now, run.slug, run.run_id, run.attempt, action, "recorded after restart"))


async def _load_history(history, run: ObservedRun) -> AttemptInfo:
    """Read-only retry check. A failed read is incomplete history, not a model call."""
    if history is None:
        return AttemptInfo([], False, False, "")
    try:
        info = await history(run.owner, run.name, run.run_id)
    except Exception as exc:
        text = redact(type(exc).__name__ + ": " + str(exc))
        if _session_broken(text):
            raise StreamDropped(text) from exc
        return AttemptInfo([], False, False, "")
    if not isinstance(info, AttemptInfo):
        return AttemptInfo([], False, False, "")
    return info


async def _followup(store, run, deliver, history, *, now, send, emit, message_cap, max_retries) -> None:
    if store.count_recent("message", now) >= message_cap:
        _save(store, run, now, status="seen", retry_count=_retry_of(store, run), last_error="message cap")
        emit(format_line(now, run.slug, run.run_id, run.attempt, "skip", "message cap " + str(message_cap) + " per hour"))
        return
    passed = False
    label = ""
    decided_by = "followup"
    if run.conclusion == "success":
        info = await _load_history(history, run)
        passed = bool(info.passed_on_retry)
        if passed:
            label = "flaky"
            decided_by = "history rule"
    try:
        text = followup_message(run.slug, run.run_id, run.attempt, run.conclusion, passed_on_retry=passed)
        detail = await deliver(text, send)
    except Exception as exc:
        _fail(store, run, now, redact(type(exc).__name__ + ": " + str(exc)), emit, max_retries)
        return
    store.record("message", now)
    slack_ts = parse_message_ts(str(detail or ""))
    _save(
        store,
        run,
        now,
        status="notified",
        label=label,
        decided_by=decided_by,
        notified_at=iso(now),
        slack_ts=slack_ts,
    )
    reason = "sent" if send else "dry-run"
    if decided_by == "history rule":
        reason += " label=flaky decided_by=history rule"
    elif run.conclusion == "success":
        reason += " retry not confirmed"
    emit(format_line(now, run.slug, run.run_id, run.attempt, "followup", reason))
    if detail:
        emit(str(detail))


async def _triage(store, run, triage, *, now, send, emit, message_cap, escalation_cap, max_retries) -> None:
    if store.count_recent("message", now) >= message_cap:
        retry_count = _retry_of(store, run)
        _save(store, run, now, status="seen", retry_count=retry_count, last_error="message cap")
        emit(format_line(now, run.slug, run.run_id, run.attempt, "skip", "message cap " + str(message_cap) + " per hour"))
        return
    if store.count_recent("escalation", now) >= escalation_cap:
        retry_count = _retry_of(store, run)
        _save(store, run, now, status="seen", retry_count=retry_count, last_error="escalation cap")
        emit(
            format_line(
                now,
                run.slug,
                run.run_id,
                run.attempt,
                "skip",
                "escalation cap " + str(escalation_cap) + " per hour",
            )
        )
        return
    emit(format_line(now, run.slug, run.run_id, run.attempt, "triage"))
    try:
        outcome = await triage(run.owner, run.name, run.run_id)
    except Exception as exc:
        text = redact(type(exc).__name__ + ": " + str(exc))
        _fail(store, run, now, text, emit, max_retries)
        if _session_broken(text):
            raise StreamDropped(text) from exc
        return
    if outcome.used_llm:
        store.record("escalation", now)
    if outcome.ok and outcome.delivered and outcome.label in LABELS:
        # triaged is durable before the notified write. A crash in between
        # resumes at notified and does not call the graph or Slack again.
        slack_ts = parse_message_ts(outcome.detail or "")
        _save(
            store,
            run,
            now,
            status="triaged",
            label=outcome.label,
            decided_by=outcome.decided_by,
            slack_ts=slack_ts,
        )
        store.record("message", now)
        _save(
            store,
            run,
            now,
            status="notified",
            label=outcome.label,
            decided_by=outcome.decided_by,
            notified_at=iso(now),
            slack_ts=slack_ts,
        )
        action = "sent" if send else "dry-run"
        emit(
            format_line(
                now,
                run.slug,
                run.run_id,
                run.attempt,
                action,
                "label=" + outcome.label + " decided_by=" + (outcome.decided_by or "unknown"),
            )
        )
        if outcome.detail:
            emit(outcome.detail)
        return
    text = outcome.error or "triage did not produce a message"
    _fail(store, run, now, text, emit, max_retries)
    if _session_broken(text):
        raise StreamDropped(text)


def _retry_of(store: Store, run: ObservedRun) -> int:
    row = store.get(run.slug, run.run_id, run.attempt)
    if row is None:
        return 0
    return row.retry_count


def _fail(store: Store, run: ObservedRun, now: datetime, text: str, emit, max_retries: int) -> None:
    count = _retry_of(store, run) + 1
    status = "failed" if count >= max_retries else "seen"
    _save(store, run, now, status=status, retry_count=count, last_error=text)
    reason = "triage failed (" + str(count) + "/" + str(max_retries) + "): " + text
    if status == "failed":
        reason += ", marked failed"
    emit(format_line(now, run.slug, run.run_id, run.attempt, "error", reason))


def _parse_since(text: str) -> datetime:
    try:
        return as_utc_text(text)
    except ValueError as exc:
        raise SystemExit("--since must be an ISO-8601 timestamp") from exc


def as_utc_text(text: str) -> datetime:
    raw = text.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = datetime.fromisoformat(raw)
    return as_utc(parsed)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Watch GitHub Actions or Azure Pipelines runs and triage new failures.")
    parser.add_argument("--source", choices=("github", "azure"), default="github")
    parser.add_argument("--repo", action="append", required=True, help="owner/repo, or org/project when --source azure")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL, help="Seconds between polls (default 60)")
    parser.add_argument("--limit", type=int, default=POLL_LIMIT, help="Maximum runs handled per poll (default 5)")
    parser.add_argument("--grace", type=float, default=DEFAULT_GRACE, help="Seconds to wait before the first triage (default 300)")
    parser.add_argument("--send", action="store_true", help="Post to Slack. Without this flag, the run is a dry-run.")
    parser.add_argument("--once", action="store_true", help="Poll one time and exit")
    parser.add_argument("--since", help="Only runs created at or after this ISO-8601 time. Replaces the stored cutoff.")
    return parser


async def _sleep(seconds: float, stop: asyncio.Event) -> None:
    remaining = seconds
    while remaining > 0 and not stop.is_set():
        step = min(1.0, remaining)
        try:
            await asyncio.sleep(step)
        except asyncio.CancelledError:
            stop.set()
            return
        remaining -= step


async def _session_loop(session, store, repos, notifier, stop, args) -> None:
    send = bool(args.send)
    while not stop.is_set():
        now = datetime.now(timezone.utc)
        if not store.renew(now, LEASE_SECONDS, os.getpid()):
            print(format_line(now, "watch", "-", 0, "error", "lease lost"), flush=True)
            stop.set()
            return
        runs: list[ObservedRun] = []
        older = 0
        for slug in repos:
            owner, name = split_slug(slug)
            batch, count = await list_completed_runs(session, owner, name, store.cutoff)
            runs.extend(batch)
            older += count
        print(
            format_line(now, "watch", "-", 0, "poll", "checked=" + str(len(runs)) + " before_cutoff=" + str(older)),
            flush=True,
        )

        async def triage(owner: str, name: str, run_id: str) -> Outcome:
            fresh = datetime.now(timezone.utc)
            store.renew(fresh, LEASE_SECONDS, os.getpid())
            return await triage_run(session, notifier, send, owner, name, run_id)

        async def deliver(text: str, sending: bool) -> str:
            return await notifier.post_text(text, send=sending)

        async def history(owner: str, name: str, run_id: str) -> AttemptInfo:
            source = GitHubActionsSource(session)
            return await source.read_history(owner, name, int(run_id))

        await process_poll(
            store,
            runs,
            triage,
            deliver,
            now=now,
            grace=args.grace,
            send=send,
            emit=lambda line: print(line, flush=True),
            poll_limit=args.limit,
            history=history,
        )
        if args.once or stop.is_set():
            return
        await _sleep(args.interval, stop)


async def _azure_loop(client, store, repos, notifier, stop, args) -> None:
    """Poll public Azure builds. Rows are stored as azure:org/project. No GitHub session is opened."""
    send = bool(args.send)
    while not stop.is_set():
        now = datetime.now(timezone.utc)
        if not store.renew(now, LEASE_SECONDS, os.getpid()):
            print(format_line(now, "watch", "-", 0, "error", "lease lost"), flush=True)
            stop.set()
            return
        runs: list[ObservedRun] = []
        older = 0
        for slug in repos:
            org, name = split_slug(slug)
            batch, count = await list_azure_completed_runs(client, org, name, store.cutoff)
            runs.extend(batch)
            older += count
        print(
            format_line(now, "watch", "-", 0, "poll", "checked=" + str(len(runs)) + " before_cutoff=" + str(older)),
            flush=True,
        )

        async def triage(owner: str, name: str, run_id: str) -> Outcome:
            fresh = datetime.now(timezone.utc)
            store.renew(fresh, LEASE_SECONDS, os.getpid())
            return await triage_azure_run(client, notifier, send, owner, name, run_id)

        async def deliver(text: str, sending: bool) -> str:
            return await notifier.post_text(text, send=sending)

        async def history(owner: str, name: str, run_id: str) -> AttemptInfo:
            return AttemptInfo([1], False, False, _HISTORY_NOTE)

        await process_poll(
            store,
            runs,
            triage,
            deliver,
            now=now,
            grace=args.grace,
            send=send,
            emit=lambda line: print(line, flush=True),
            poll_limit=args.limit,
            history=history,
        )
        if args.once or stop.is_set():
            return
        await _sleep(args.interval, stop)


async def amain(args) -> None:
    repos = []
    for slug in args.repo:
        split_slug(slug)
        repos.append(slug)
    now = datetime.now(timezone.utc)
    since = _parse_since(args.since) if args.since else None
    store = Store.open(Path(__file__).resolve().parent, send=bool(args.send), now=now, since=since)
    stop = asyncio.Event()
    presses = {"count": 0}

    def _request_stop(signum, frame) -> None:
        presses["count"] += 1
        stop.set()
        if presses["count"] >= 2:
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _request_stop)
    if not store.acquire(now, LEASE_SECONDS, os.getpid()):
        print(format_line(now, "watch", "-", 0, "error", "another watcher holds the lease for this mode"), flush=True)
        store.close()
        raise SystemExit(1)
    notifier = SlackNotifier()
    mode = "send" if args.send else "dry-run"
    print(
        format_line(
            now,
            "watch",
            "-",
            0,
            "start",
            "mode="
            + mode
            + " source="
            + args.source
            + " repos="
            + ",".join(repos)
            + " interval="
            + str(args.interval)
            + " grace="
            + str(args.grace)
            + " cutoff="
            + iso(store.cutoff),
        ),
        flush=True,
    )
    try:
        while not stop.is_set():
            try:
                if args.source == "azure":
                    async with open_azure_client() as client:
                        await _azure_loop(client, store, repos, notifier, stop, args)
                else:
                    async with open_github_session() as session:
                        await _session_loop(session, store, repos, notifier, stop, args)
            except (PollError, StreamDropped) as exc:
                now = datetime.now(timezone.utc)
                print(format_line(now, "watch", "-", 0, "error", "reconnecting: " + redact(str(exc))), flush=True)
            except Exception as exc:
                now = datetime.now(timezone.utc)
                print(format_line(now, "watch", "-", 0, "error", "reconnecting: " + redact(type(exc).__name__ + ": " + str(exc))), flush=True)
            if args.once or stop.is_set():
                break
            await _sleep(args.interval, stop)
    finally:
        store.release(os.getpid())
        store.close()
        shutdown_tracing()
        print(format_line(datetime.now(timezone.utc), "watch", "-", 0, "stop", mode), flush=True)


def main() -> None:
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args()
    print(tracing_line(), flush=True)
    if args.interval < 1:
        raise SystemExit("--interval must be at least 1 second")
    if args.grace < 0:
        raise SystemExit("--grace must be zero or greater")
    if args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        print(format_line(datetime.now(timezone.utc), "watch", "-", 0, "stop", "interrupted"), flush=True)
    except SystemExit:
        raise
    finally:
        shutdown_tracing()


if __name__ == "__main__":
    main()
