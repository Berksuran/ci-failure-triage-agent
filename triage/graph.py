"""CI triage graph: fetch failed-job logs, classify with D3 config B, report.

Log text is untrusted. Tool names are fixed constants, and tool arguments are
only owner, repo, run id, and job id from the Actions API. A log line never
selects a tool and is never interpolated into a command.
"""

import json
import re
import time
from typing import Literal, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from triage.classifier import (
    CRITERIA_B,
    D3_TIMEOUT_SECONDS,
    INSTRUCTIONS,
    ask_d3,
    compress,
    join_job_logs,
    relevant_lines,
)
from triage.mcp_session import ClientSession
from triage.state import TriageState

PAGE_SIZE = 100
MAX_PAGES = 10
TAIL_LINES = 500
_URL = re.compile(r"https?://\S+")
_SECRET = re.compile(r"(Bearer\s+)\S+|\b(?:gho|ghp|ghu|ghs|github_pat)_[A-Za-z0-9_]+\b", re.I)


class TriageContext(TypedDict):
    """Run-scoped inputs. The session is not graph state and is not checkpointed."""

    session: ClientSession


def _redact(text: str) -> str:
    text = _SECRET.sub("[redacted]", text)
    text = _URL.sub("[url]", text)
    return text[:300]


def _reason(exc: BaseException) -> str:
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return _redact(f"{type(exc).__name__}: {exc}")


def _ascii(text: str) -> str:
    collapsed = " ".join(text.replace("\ufeff", "").split())
    if len(collapsed) > 180:
        collapsed = collapsed[:180] + "..."
    return collapsed.encode("ascii", "backslashreplace").decode("ascii")


def _result_text(result) -> str:
    return "\n".join(getattr(block, "text", "") or "" for block in (result.content or []))


async def _call_json(session: ClientSession, name: str, arguments: dict, timeout: float) -> tuple[dict | None, str | None]:
    try:
        result = await session.call_tool(name, arguments, read_timeout_seconds=timeout)
    except Exception as exc:
        return None, _reason(exc)
    text = _result_text(result)
    if result.is_error:
        return None, _redact(text or "tool reported an error")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None, "GitHub MCP returned non-JSON tool output"
    if not isinstance(payload, dict):
        return None, "GitHub MCP returned an unexpected tool payload"
    return payload, None


def _jobs_from_payload(payload: dict) -> tuple[list[dict], int | None]:
    jobs = payload.get("jobs")
    if isinstance(jobs, dict):
        total = jobs.get("total_count")
        inner = jobs.get("jobs")
        if isinstance(inner, list):
            return [job for job in inner if isinstance(job, dict)], total if isinstance(total, int) else None
    if isinstance(jobs, list):
        return [job for job in jobs if isinstance(job, dict)], None
    return [], None


def _job_key(job: dict) -> str:
    name = str(job.get("name") or job.get("id") or "job")
    attempt = job.get("run_attempt")
    if attempt:
        return name + " (attempt " + str(attempt) + ")"
    return name


def _log_body(payload: dict) -> str | None:
    content = payload.get("logs_content")
    if isinstance(content, str) and content.strip():
        return content.lstrip("\ufeff")
    return None


async def fetch_logs(state: TriageState, runtime: Runtime) -> dict:
    started = time.perf_counter()

    def finish(update: dict) -> dict:
        update["timings"] = {"fetch_logs": time.perf_counter() - started}
        return update

    session = None if runtime.context is None else runtime.context.get("session")
    if session is None:
        return finish({"error": "GitHub MCP session is not open"})
    ref = state.get("run_ref")
    if not ref:
        return finish({"error": "No run reference was provided"})

    owner = ref["owner"]
    repo = ref["repo"]
    run_id = ref["run_id"]
    jobs: list[dict] = []
    seen: set[int] = set()
    try:
        for page in range(1, MAX_PAGES + 1):
            # Arguments are the parsed run plus fixed method names. No log text.
            payload, error = await _call_json(
                session,
                "actions_list",
                {
                    "method": "list_workflow_jobs",
                    "owner": owner,
                    "repo": repo,
                    "resource_id": str(run_id),
                    "page": page,
                    "perPage": PAGE_SIZE,
                    "workflow_jobs_filter": {"filter": "all"},
                },
                60,
            )
            if error:
                return finish({"error": "Could not list jobs: " + error})
            batch, total = _jobs_from_payload(payload or {})
            fresh = []
            for job in batch:
                job_id = job.get("id")
                if not isinstance(job_id, int) or job_id in seen:
                    continue
                seen.add(job_id)
                fresh.append(job)
            jobs.extend(fresh)
            if not fresh or len(batch) < PAGE_SIZE or (total is not None and len(jobs) >= total):
                break
    except Exception as exc:
        return finish({"error": "Could not list jobs: " + _reason(exc)})

    failed = [job for job in jobs if job.get("conclusion") == "failure"]
    if not failed:
        return finish({"error": "No failed jobs found for " + owner + "/" + repo + "/" + str(run_id)})

    logs: dict[str, str] = {}
    notes: list[str] = []
    for job in failed:
        job_id = job["id"]
        payload, error = await _call_json(
            session,
            "get_job_logs",
            {
                "owner": owner,
                "repo": repo,
                "job_id": job_id,
                "return_content": True,
                "tail_lines": TAIL_LINES,
            },
            120,
        )
        key = _job_key(job)
        if error or payload is None:
            notes.append(key + ": " + (error or "empty response"))
            continue
        body = _log_body(payload)
        if body is None:
            notes.append(key + ": logs not available")
            continue
        logs[key] = body

    note = " ".join(notes)
    if not logs:
        detail = note or "GitHub returned no log text"
        return finish({"error": "Logs are not available. " + detail, "fetch_note": note})
    update: dict = {"job_logs": logs}
    if note:
        update["fetch_note"] = note
    return finish(update)


def classify(state: TriageState) -> dict:
    started = time.perf_counter()
    logs = state.get("job_logs") or {}
    compressed = compress(join_job_logs(logs))
    with httpx.Client(timeout=D3_TIMEOUT_SECONDS) as client:
        answer, error, _latency = ask_d3(client, compressed, INSTRUCTIONS, CRITERIA_B)
    timings = {"classify": time.perf_counter() - started}
    if error or answer is None:
        return {"error": error or "D3 returned no answer", "timings": timings}
    return {
        "label": answer.get("choice"),
        "probabilities": answer.get("probabilities"),
        "confidence": answer.get("confidence"),
        "timings": timings,
    }


def _fmt_confidence(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def report(state: TriageState) -> dict:
    ref = state.get("run_ref") or {}
    owner = str(ref.get("owner", ""))
    repo = str(ref.get("repo", ""))
    run_id = ref.get("run_id", "")
    logs = state.get("job_logs") or {}
    chars = sum(len(text) for text in logs.values())
    lines = [
        "run: " + owner + "/" + repo + "/" + str(run_id),
        "repo: " + owner + "/" + repo,
    ]
    if logs:
        lines.append("logs: available (" + str(len(logs)) + " jobs, " + str(chars) + " chars)")
    else:
        lines.append("logs: not available")
    note = state.get("fetch_note")
    if note:
        lines.append("fetch note: " + _ascii(note))
    error = state.get("error")
    if error:
        lines.append("label: n/a")
        lines.append("confidence: n/a")
        lines.append("error: " + _ascii(error))
    else:
        lines.append("label: " + str(state.get("label")))
        lines.append("confidence: " + _fmt_confidence(state.get("confidence")))
        probabilities = state.get("probabilities") or {}
        if isinstance(probabilities, dict) and probabilities:
            rendered = " ".join(
                key + "=" + _fmt_confidence(value if isinstance(value, float) else None)
                for key, value in probabilities.items()
            )
            lines.append("probabilities: " + rendered)
    picked = relevant_lines(logs) if logs else []
    lines.append("relevant lines:")
    if not picked:
        lines.append("  (none)")
    for index, line in enumerate(picked, start=1):
        lines.append("  " + str(index) + ". " + _ascii(line))
    timings = state.get("timings") or {}
    if timings:
        rendered_times = " ".join(name + "=" + f"{seconds:.2f}s" for name, seconds in timings.items())
        lines.append("timings: " + rendered_times)
    return {"report": "\n".join(lines)}


def after_fetch(state: TriageState) -> Literal["classify", "report"]:
    if state.get("error"):
        return "report"
    return "classify"


def build_graph():
    graph = StateGraph(TriageState, context_schema=TriageContext)
    graph.add_node("fetch_logs", fetch_logs)
    graph.add_node("classify", classify)
    graph.add_node("report", report)
    graph.add_edge(START, "fetch_logs")
    graph.add_conditional_edges("fetch_logs", after_fetch)
    graph.add_edge("classify", "report")
    graph.add_edge("report", END)
    return graph.compile()
