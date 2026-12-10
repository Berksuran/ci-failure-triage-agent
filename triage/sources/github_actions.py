"""GitHub Actions adapter. Tool names and attempt fields stay in this file.

passed_on_retry is decided here because a GitHub run_attempt is not how every
CI system records a retry. The graph only reads the bool on FailureEvent.
"""

import asyncio
import json
import re

import anyio
import httpx
from mcp import ClientSession

from triage.events import AttemptInfo, FailureEvent
from triage.sources.base import add_counts, scrub_secrets
from triage.tracing import history_fields, observation, span_update

PAGE_SIZE = 100
MAX_PAGES = 10
TAIL_LINES = 500
MCP_ATTEMPTS = 3
MCP_BACKOFF_SECONDS = 0.4
LOG_CONCURRENCY = 4

_URL = re.compile(r"https?://\S+")
_SECRET = re.compile(r"(Bearer\s+)\S+|\b(?:gho|ghp|ghu|ghs|github_pat)_[A-Za-z0-9_]+\b", re.I)
_PERMANENT = re.compile(
    r"\b(401|403|404)\b|unauthorized|forbidden|not found|bad credentials|requires authentication|"
    r"resource not accessible|insufficient permission",
    re.I,
)
_TRANSIENT = re.compile(
    r"\b(408|429|500|502|503|504)\b|timeout|timed out|connection reset|connection aborted|"
    r"broken pipe|server error|peer closed|disconnect|temporarily unavailable|temporarily|"
    r"remoteprotocol|closed stream|stream error|\bGOAWAY\b|\bCANCEL\b",
    re.I,
)
_STREAM_ERRORS = (
    httpx.TransportError,
    httpx.TimeoutException,
    TimeoutError,
    ConnectionError,
    anyio.ClosedResourceError,
    anyio.BrokenResourceError,
    anyio.EndOfStream,
)
_RUN_URL = re.compile(r"github\.com/([^/]+)/([^/]+)/actions/runs/(\d+)")
_RUN_SLUG = re.compile(r"^([^/\s]+)/([^/\s]+)/(\d+)$")


class SourceFailure(Exception):
    """A fetch that should skip classification. The message is already redacted."""


def parse_github_run(text: str) -> tuple[str, str, int]:
    stripped = text.strip().rstrip("/")
    match = _RUN_URL.search(stripped) or _RUN_SLUG.fullmatch(stripped)
    if match is None:
        raise SystemExit("Expected a run URL or owner/repo/run_id")
    return match.group(1), match.group(2), int(match.group(3))


def _redact(text: str) -> str:
    text = _SECRET.sub("[redacted]", text)
    text = _URL.sub("[url]", text)
    return text[:300]


def _reason(exc: BaseException) -> str:
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return _redact(f"{type(exc).__name__}: {exc}")


def _leaves(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        leaves: list[BaseException] = []
        for child in exc.exceptions:
            leaves.extend(_leaves(child))
        return leaves
    return [exc]


def _permanent_failure(text: str) -> bool:
    return _PERMANENT.search(text) is not None


def _transient_failure(text: str) -> bool:
    if _permanent_failure(text):
        return False
    return _TRANSIENT.search(text) is not None


def _retry_exception(exc: BaseException) -> bool:
    """Retry transport failures. 401, 403, and 404 are final."""
    leaves = _leaves(exc)
    for leaf in leaves:
        if isinstance(leaf, httpx.HTTPStatusError) and leaf.response.status_code in (401, 403, 404):
            return False
        if _permanent_failure(str(leaf)):
            return False
    for leaf in leaves:
        if isinstance(leaf, httpx.HTTPStatusError):
            if leaf.response.status_code in (408, 429, 500, 502, 503, 504):
                return True
            continue
        if isinstance(leaf, _STREAM_ERRORS) or _transient_failure(str(leaf)):
            return True
    return False


def _retry_tool_error(text: str) -> bool:
    """Retry an MCP tool result whose text is a transient stream or HTTP failure."""
    return _transient_failure(text)


def _result_text(result) -> str:
    return "\n".join(getattr(block, "text", "") or "" for block in (result.content or []))


def _call_label(name: str, arguments: dict) -> str:
    method = arguments.get("method")
    if isinstance(method, str) and method:
        return name + " " + method
    return name


async def _call_json(session: ClientSession, name: str, arguments: dict, timeout: float) -> tuple[dict | None, str | None]:
    """Call one GitHub tool. A transient tool-result error is retried; 401/403/404 are not."""
    label = _call_label(name, arguments)
    last_error = "GitHub MCP call failed"
    for attempt in range(1, MCP_ATTEMPTS + 1):
        retry = False
        try:
            result = await session.call_tool(name, arguments, read_timeout_seconds=timeout)
        except Exception as exc:
            last_error = _reason(exc)
            retry = _retry_exception(exc)
        else:
            text = _result_text(result)
            if result.is_error:
                last_error = _redact(text or "tool reported an error")
                retry = _retry_tool_error(text)
            else:
                if attempt > 1:
                    print(f"[MCP] {label} succeeded on attempt {attempt}/{MCP_ATTEMPTS}")
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    return None, "GitHub MCP returned non-JSON tool output"
                if not isinstance(payload, dict):
                    return None, "GitHub MCP returned an unexpected tool payload"
                return payload, None
        if retry and attempt < MCP_ATTEMPTS:
            print(f"[MCP] {label} attempt {attempt}/{MCP_ATTEMPTS} failed (transient): {last_error}")
            await asyncio.sleep(MCP_BACKOFF_SECONDS * (2 ** (attempt - 1)))
            continue
        if retry:
            print(f"[MCP] {label} failed after {attempt}/{MCP_ATTEMPTS} attempts: {last_error}")
        else:
            print(f"[MCP] {label} failed on attempt {attempt}/{MCP_ATTEMPTS}; not retried: {last_error}")
        return None, last_error
    return None, last_error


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


def _workflow_name(run: dict) -> str:
    """Workflow display name from the run payload. Empty when the source omitted it."""
    name = run.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    path = run.get("path")
    if isinstance(path, str) and path.strip():
        return path.strip().rsplit("/", 1)[-1]
    return ""


def _run_from_payload(payload: dict) -> dict:
    for key in ("workflow_run", "run"):
        inner = payload.get(key)
        if isinstance(inner, dict) and "run_attempt" in inner:
            return inner
    return payload


async def _list_jobs(session: ClientSession, owner: str, repo: str, run_id: int) -> tuple[list[dict] | None, str | None, bool]:
    jobs: list[dict] = []
    seen: set[int] = set()
    truncated = False
    for page in range(1, MAX_PAGES + 1):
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
            return None, error, False
        batch, total = _jobs_from_payload(payload or {})
        fresh = []
        for job in batch:
            job_id = job.get("id")
            if not isinstance(job_id, int) or job_id in seen:
                continue
            seen.add(job_id)
            fresh.append(job)
        jobs.extend(fresh)
        page_full = len(batch) >= PAGE_SIZE and (total is None or len(jobs) < total)
        if not fresh or not page_full:
            break
        if page == MAX_PAGES:
            truncated = True
    return jobs, None, truncated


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


def _history(run: dict | None, jobs: list[dict], run_error: str | None, truncated: bool) -> AttemptInfo:
    """Same rule as stage 9. Incomplete history never counts as a passed retry."""
    if run is None:
        return AttemptInfo([], False, False, "Could not read the workflow run (" + (run_error or "empty response") + "), so passed_on_retry is false.")
    run_attempt = run.get("run_attempt")
    status = run.get("status")
    conclusion = run.get("conclusion")
    head_sha = run.get("head_sha") if isinstance(run.get("head_sha"), str) else ""
    known = [run_attempt] if isinstance(run_attempt, int) else []
    latest = (
        f"Latest attempt {run_attempt} has status {status} and conclusion {conclusion}. head_sha {head_sha or 'missing'}."
    )
    in_progress = status != "completed" or conclusion is None
    if truncated:
        return AttemptInfo(
            known,
            False,
            False,
            latest + " The job list was truncated, so passed_on_retry is false.",
        )
    attempts = sorted({job["run_attempt"] for job in jobs if isinstance(job.get("run_attempt"), int)})
    if not attempts and known:
        attempts = known
    attempt1_failed = any(job.get("run_attempt") == 1 and job.get("conclusion") == "failure" for job in jobs)
    sha_ok = bool(head_sha) and all(job.get("head_sha") == head_sha for job in jobs)
    passed = (
        not in_progress
        and conclusion == "success"
        and isinstance(run_attempt, int)
        and run_attempt > 1
        and attempt1_failed
        and sha_ok
    )
    if in_progress:
        note = latest + " The run is still in progress, so passed_on_retry is false."
    elif passed:
        rendered = ",".join(str(item) for item in attempts) if attempts else "none"
        note = (
            latest
            + " Attempt 1 has a failed job and every job head_sha matches, so passed_on_retry is true. Attempts "
            + rendered
            + "."
        )
    elif isinstance(run_attempt, int) and run_attempt <= 1:
        note = latest + " There is no later attempt, so passed_on_retry is false."
    elif not sha_ok:
        note = latest + " Job head_sha values do not all match the run, so passed_on_retry is false."
    elif not attempt1_failed:
        note = latest + " Attempt 1 has no failed job, so passed_on_retry is false."
    else:
        note = latest + " The latest attempt did not succeed after an attempt-1 failure, so passed_on_retry is false."
    return AttemptInfo(attempts, passed, True, note)


class GitHubActionsSource:
    def __init__(self, session: ClientSession):
        self._session = session

    async def read_history(self, owner: str, repo: str, run_id: int) -> AttemptInfo:
        """Jobs and the workflow run only. No logs and no model call.

        passed_on_retry is true only when the latest attempt succeeded, attempt
        1 has a failed job, and every job head_sha matches the run.
        """
        jobs, error, truncated = await _list_jobs(self._session, owner, repo, run_id)
        if error or jobs is None:
            return AttemptInfo([], False, False, "Could not list jobs, so passed_on_retry is false.")
        payload, run_error = await _call_json(
            self._session,
            "actions_get",
            {
                "method": "get_workflow_run",
                "owner": owner,
                "repo": repo,
                "resource_id": str(run_id),
            },
            60,
        )
        run = _run_from_payload(payload) if payload else None
        return _history(run, jobs, run_error, truncated)

    async def fetch(self, run_ref: str) -> FailureEvent:
        owner, repo, run_id = parse_github_run(run_ref)
        jobs, error, truncated = await _list_jobs(self._session, owner, repo, run_id)
        if error or jobs is None:
            raise SourceFailure("Could not list jobs: " + (error or "empty response"))
        failed = [job for job in jobs if job.get("conclusion") == "failure"]
        if not failed:
            raise SourceFailure("No failed jobs found for " + owner + "/" + repo + "/" + str(run_id))

        semaphore = asyncio.Semaphore(LOG_CONCURRENCY)

        async def download(job: dict) -> tuple[str, str | None, str | None]:
            async with semaphore:
                payload, download_error = await _call_json(
                    self._session,
                    "get_job_logs",
                    {
                        "owner": owner,
                        "repo": repo,
                        "job_id": job["id"],
                        "return_content": True,
                        "tail_lines": TAIL_LINES,
                    },
                    120,
                )
            key = _job_key(job)
            if download_error or payload is None:
                return key, None, download_error or "empty response"
            body = _log_body(payload)
            if body is None:
                return key, None, "logs not available"
            return key, body, None

        downloaded = await asyncio.gather(*(download(job) for job in failed))
        logs: dict[str, str] = {}
        notes: list[str] = []
        redactions: dict[str, int] = {}
        for key, body, note in downloaded:
            if body is None:
                notes.append(key + ": " + (note or "empty response"))
                continue
            cleaned, counts = scrub_secrets(body)
            add_counts(redactions, counts)
            logs[key] = cleaned
        fetch_note = " ".join(notes)
        if not logs:
            detail = fetch_note or "GitHub returned no log text"
            raise SourceFailure("Logs are not available. " + detail)

        payload, run_error = await _call_json(
            self._session,
            "actions_get",
            {
                "method": "get_workflow_run",
                "owner": owner,
                "repo": repo,
                "resource_id": str(run_id),
            },
            60,
        )
        run = _run_from_payload(payload) if payload else None
        with observation("history") as hist:
            attempts = _history(run, jobs, run_error, truncated)
            span_update(hist, output=history_fields(attempts))
        html_url = ""
        if isinstance(run, dict) and isinstance(run.get("html_url"), str):
            html_url = run["html_url"]
        if not html_url:
            html_url = "https://github.com/" + owner + "/" + repo + "/actions/runs/" + str(run_id)
        branch = ""
        sha = ""
        workflow = ""
        if isinstance(run, dict):
            if isinstance(run.get("head_branch"), str):
                branch = run["head_branch"]
            if isinstance(run.get("head_sha"), str):
                sha = run["head_sha"]
            workflow = _workflow_name(run)
        return FailureEvent(
            source="github_actions",
            repo=owner + "/" + repo,
            run_id=str(run_id),
            run_url=html_url,
            ref=branch,
            sha=sha,
            workflow=workflow,
            job_logs=logs,
            attempts=attempts,
            fetch_note=fetch_note,
            redactions=redactions,
        )
