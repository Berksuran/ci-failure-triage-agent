"""Azure Pipelines adapter for public projects.

Anonymous GETs only. This module never sets an Authorization header.
Retry history is not computed here: passed_on_retry and history_complete
stay false, and the history note says the check was not done.
"""

import asyncio
import json
from datetime import datetime
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx

from triage.events import AttemptInfo, FailureEvent
from triage.notify.message import neutralize_key_line
from triage.sources.base import add_counts, scrub_secrets
from triage.sources.github_actions import SourceFailure
from triage.tracing import history_fields, observation, span_update
from watcher.poller import ObservedRun, as_utc

API_VERSION = "7.1"
FULL_LOG_LINES = 5000
TAIL_LINES = 2000
MAX_LOG_BYTES = 2 * 1024 * 1024
MAX_FAILED_JOBS = 5
MAX_ISSUE_LINES = 20
ISSUE_LIMIT = 2000
REQUEST_ATTEMPTS = 3
RETRY_STATUS = frozenset((429, 500, 502, 503, 504))
_BACKOFF_SECONDS = 0.05

_RESULT = {
    "failed": "failure",
    "succeeded": "success",
    "canceled": "canceled",
    "partiallySucceeded": "partiallySucceeded",
}

_HISTORY_NOTE = (
    "Azure retry history was not checked, so passed_on_retry is false "
    "and history_complete is false."
)
_MISSING_MARKER = (
    "The kept log slice has no ##[error] line and the timeline has no error issue."
)


def open_azure_client() -> httpx.AsyncClient:
    """Client for public reads. No token and no redirect to a sign-in page."""
    timeout = httpx.Timeout(30.0, connect=10.0, read=60.0)
    return httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=False,
        headers={"X-TFS-FedAuthRedirect": "Suppress"},
    )


def parse_azure_run(text: str) -> tuple[str, str, int]:
    """org, project, and build id. A GitHub URL is rejected."""
    stripped = text.strip()
    lowered = stripped.lower()
    if "github.com" in lowered:
        raise SystemExit("A GitHub URL cannot be used with --source azure")
    if lowered.startswith("http://") or lowered.startswith("https://"):
        return _parse_azure_url(stripped)
    match_text = stripped.rstrip("/")
    parts = match_text.split("/")
    if len(parts) != 3 or not parts[0] or not parts[1] or not parts[2].isdigit() or any(ch.isspace() for ch in match_text):
        raise SystemExit("Expected org/project/build_id or a dev.azure.com build URL")
    return parts[0], parts[1], int(parts[2])


def _parse_azure_url(text: str) -> tuple[str, str, int]:
    parsed = urlparse(text)
    if parsed.netloc.lower() != "dev.azure.com":
        raise SystemExit("Expected a dev.azure.com build URL")
    parts = [unquote(part) for part in parsed.path.split("/") if part]
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise SystemExit("Expected a dev.azure.com build URL")
    raw_id = ""
    for key, values in parse_qs(parsed.query).items():
        if key.lower() == "buildid" and values:
            raw_id = values[0]
            break
    if not raw_id.isdigit():
        raise SystemExit("Expected a dev.azure.com build URL with buildId")
    return parts[0], parts[1], int(raw_id)


def _api(org: str, project: str, suffix: str) -> str:
    safe_org = quote(org, safe="")
    safe_project = quote(project, safe="")
    return "https://dev.azure.com/" + safe_org + "/" + safe_project + "/_apis/build/" + suffix


def _with_version(suffix: str) -> str:
    join = "&" if "?" in suffix else "?"
    return suffix + join + "api-version=" + API_VERSION


def parse_azure_time(value: object) -> datetime | None:
    """Azure finish times often have more than six fractional digits."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    if "." in text:
        head, tail = text.split(".", 1)
        digits = ""
        suffix = ""
        for char in tail:
            if char.isdigit() and not suffix:
                digits += char
            else:
                suffix += char
        if digits:
            text = head + "." + digits[:6] + suffix
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return as_utc(parsed)


def _int_id(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def _log_id(record: dict) -> int | None:
    log = record.get("log")
    if not isinstance(log, dict):
        return None
    return _int_id(log.get("id"))


def _line_counts(payload: dict) -> dict[int, int]:
    rows = payload.get("value")
    if not isinstance(rows, list):
        return {}
    counts: dict[int, int] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        log_id = _int_id(row.get("id"))
        count = row.get("lineCount")
        if log_id is None or isinstance(count, bool) or not isinstance(count, int) or count < 0:
            continue
        counts[log_id] = count
    return counts


def _records(payload: dict) -> list[dict]:
    rows = payload.get("records")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _failed_jobs(records: list[dict]) -> list[dict]:
    return [row for row in records if row.get("type") == "Job" and row.get("result") == "failed"]


def _failed_tasks(records: list[dict], job_id: object) -> list[dict]:
    if not isinstance(job_id, str) or not job_id:
        return []
    return [
        row
        for row in records
        if row.get("type") == "Task" and row.get("result") == "failed" and row.get("parentId") == job_id
    ]


def _error_issues(records: list[dict]) -> list[str]:
    """type=error messages only. Warnings stay out. Text is neutralized like a log line."""
    lines: list[str] = []
    for record in records:
        issues = record.get("issues")
        if not isinstance(issues, list):
            continue
        for issue in issues:
            if not isinstance(issue, dict) or issue.get("type") != "error":
                continue
            message = issue.get("message")
            if not isinstance(message, str) or not message.strip():
                continue
            lines.append(neutralize_key_line(message.strip(), ISSUE_LIMIT))
            if len(lines) >= MAX_ISSUE_LINES:
                return lines
    return lines


def _job_key(job: dict, tasks: list[dict]) -> str:
    name = str(job.get("name") or "job").strip() or "job"
    task_names = [str(task.get("name") or "").strip() for task in tasks]
    task_names = [label for label in task_names if label]
    if not task_names:
        return name
    return name + " / " + ", ".join(task_names)


def _prepend_issues(issues: list[str], text: str) -> str:
    if not issues:
        return text
    block = "[timeline errors]\n" + "\n".join(issues)
    if not text:
        return block
    # The blank line ends the issue block so later log lines stay out of that rank.
    return block + "\n\n" + text


def _trim_bytes(raw: bytes, limit: int = MAX_LOG_BYTES) -> tuple[bytes, bool]:
    if len(raw) <= limit:
        return raw, False
    return raw[-limit:], True


def _attempt_numbers(records: list[dict]) -> list[int]:
    """One number, the max attempt on this timeline. A longer list would claim a retry result."""
    found: list[int] = []
    for record in records:
        attempt = record.get("attempt")
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            continue
        found.append(attempt)
    if not found:
        return [1]
    return [max(found)]


def _history() -> AttemptInfo:
    return AttemptInfo([1], False, False, _HISTORY_NOTE)


def _string(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def builds_to_runs(payload: dict, org: str, project: str) -> list[ObservedRun]:
    """Map one builds page. The storage key is azure:org/project. Attempt stays 1."""
    rows = payload.get("value")
    if not isinstance(rows, list):
        return []
    key = "azure:" + org + "/" + project
    runs: list[ObservedRun] = []
    for item in rows:
        if not isinstance(item, dict) or item.get("status") != "completed":
            continue
        build_id = item.get("id")
        if isinstance(build_id, bool) or not isinstance(build_id, int):
            continue
        result = item.get("result")
        if not isinstance(result, str) or not result:
            continue
        finished = parse_azure_time(item.get("finishTime"))
        if finished is None:
            continue
        runs.append(
            ObservedRun(
                owner=org,
                name=project,
                run_id=str(build_id),
                attempt=1,
                status="completed",
                conclusion=_RESULT.get(result, result),
                created_at=finished,
                updated_at=finished,
                repo_key=key,
            )
        )
    return runs


class AzurePipelinesSource:
    def __init__(self, client: httpx.AsyncClient):
        self._client = client

    async def _send(self, url: str, accept: str) -> httpx.Response:
        headers = {"Accept": accept, "X-TFS-FedAuthRedirect": "Suppress"}
        delay = _BACKOFF_SECONDS
        last = "request failed"
        for attempt in range(1, REQUEST_ATTEMPTS + 1):
            try:
                response = await self._client.get(url, headers=headers)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last = type(exc).__name__
                if attempt == REQUEST_ATTEMPTS:
                    raise SourceFailure("Azure request failed: " + last) from exc
                await asyncio.sleep(delay)
                delay *= 2
                continue
            if response.status_code in RETRY_STATUS and attempt < REQUEST_ATTEMPTS:
                await asyncio.sleep(delay)
                delay *= 2
                continue
            return response
        raise SourceFailure("Azure request failed: " + last)

    async def _json(self, url: str) -> dict:
        response = await self._send(url, "application/json")
        if response.status_code != 200:
            raise SourceFailure("Azure returned status " + str(response.status_code))
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise SourceFailure("Azure returned non-JSON") from exc
        if not isinstance(payload, dict):
            raise SourceFailure("Azure returned an unexpected payload")
        return payload

    async def _log_text(self, org: str, project: str, build_id: int, log_id: int, line_count: int | None) -> tuple[str, str]:
        notes: list[str] = []
        suffix = "builds/" + str(build_id) + "/logs/" + str(log_id)
        if line_count is not None and line_count > FULL_LOG_LINES:
            start = max(1, line_count - (TAIL_LINES - 1))
            suffix += "?startLine=" + str(start) + "&endLine=" + str(line_count)
            notes.append(
                "Kept lines "
                + str(start)
                + "-"
                + str(line_count)
                + " of "
                + str(line_count)
                + " from log "
                + str(log_id)
                + "."
            )
        elif line_count is not None:
            notes.append("Kept all " + str(line_count) + " lines from log " + str(log_id) + ".")
        else:
            notes.append("Line count for log " + str(log_id) + " was missing, so the body was capped at 2 MB.")
        response = await self._send(_api(org, project, _with_version(suffix)), "text/plain")
        if response.status_code != 200:
            return "", "Log " + str(log_id) + " returned status " + str(response.status_code) + "."
        raw, trimmed = _trim_bytes(response.content)
        if trimmed:
            notes.append("Log " + str(log_id) + " exceeded 2 MB and was cut to its last 2 MB.")
        text = raw.decode("utf-8", errors="replace").lstrip("\ufeff")
        if not text.strip():
            return "", "Log " + str(log_id) + " returned an empty body."
        return text, " ".join(notes)

    async def _read_job(
        self,
        org: str,
        project: str,
        build_id: int,
        job: dict,
        tasks: list[dict],
        counts: dict[int, int],
        issues: list[str],
    ) -> tuple[str, str]:
        candidates: list[tuple[str, int]] = []
        for task in tasks:
            log_id = _log_id(task)
            if log_id is not None:
                candidates.append(("task", log_id))
        job_log = _log_id(job)
        if job_log is not None and all(log_id != job_log for _kind, log_id in candidates):
            candidates.append(("job", job_log))
        text = ""
        notes: list[str] = []
        saw_empty_task = False
        for kind, log_id in candidates:
            body, note = await self._log_text(org, project, build_id, log_id, counts.get(log_id))
            if note:
                notes.append(note)
            if body.strip():
                if saw_empty_task and kind == "job":
                    notes.append("Task log was empty, so the job log was used.")
                text = body
                break
            if kind == "task":
                saw_empty_task = True
        kept = text.strip()
        if not kept and not issues:
            notes.append(_MISSING_MARKER)
            return "", " ".join(note for note in notes if note)
        if kept and "##[error]" not in kept and not issues:
            notes.append(_MISSING_MARKER)
        return _prepend_issues(issues, text), " ".join(note for note in notes if note)

    async def fetch(self, run_ref: str) -> FailureEvent:
        org, project, build_id = parse_azure_run(run_ref)
        build = await self._json(_api(org, project, _with_version("builds/" + str(build_id))))
        timeline = await self._json(_api(org, project, _with_version("builds/" + str(build_id) + "/timeline")))
        listed = await self._json(_api(org, project, _with_version("builds/" + str(build_id) + "/logs")))
        records = _records(timeline)
        counts = _line_counts(listed)
        jobs = _failed_jobs(records)
        if not jobs:
            raise SourceFailure("No failed jobs found for " + org + "/" + project + "/" + str(build_id))
        notes: list[str] = []
        redactions: dict[str, int] = {}
        if len(jobs) > MAX_FAILED_JOBS:
            notes.append("Kept " + str(MAX_FAILED_JOBS) + " of " + str(len(jobs)) + " failed jobs.")
            jobs = jobs[:MAX_FAILED_JOBS]
        logs: dict[str, str] = {}
        for job in jobs:
            tasks = _failed_tasks(records, job.get("id"))
            issues = _error_issues([job, *tasks])
            text, note = await self._read_job(org, project, build_id, job, tasks, counts, issues)
            if note:
                notes.append(note)
            if text.strip():
                cleaned, found = scrub_secrets(text)
                add_counts(redactions, found)
                logs[_job_key(job, tasks)] = cleaned
        if not logs:
            detail = " ".join(notes) or "Azure returned no log text"
            raise SourceFailure("Logs are not available. " + detail)
        definition = build.get("definition")
        workflow = _string(definition.get("name")) if isinstance(definition, dict) else ""
        run_url = ""
        links = build.get("_links")
        if isinstance(links, dict) and isinstance(links.get("web"), dict):
            href = links["web"].get("href")
            if isinstance(href, str) and href.startswith("https://"):
                run_url = href
        if not run_url:
            run_url = (
                "https://dev.azure.com/"
                + quote(org, safe="")
                + "/"
                + quote(project, safe="")
                + "/_build/results?buildId="
                + str(build_id)
            )
        with observation("history") as hist:
            history = _history()
            history.attempts = _attempt_numbers(records)
            span_update(hist, output=history_fields(history))
        return FailureEvent(
            source="azure_pipelines",
            repo=org + "/" + project,
            run_id=str(build_id),
            run_url=run_url,
            ref=_string(build.get("sourceBranch")),
            sha=_string(build.get("sourceVersion")),
            workflow=workflow,
            job_logs=logs,
            attempts=history,
            fetch_note=" ".join(notes),
            redactions=redactions,
        )


async def list_completed_builds(
    client: httpx.AsyncClient,
    org: str,
    project: str,
    cutoff: datetime,
) -> tuple[list[ObservedRun], int]:
    """Pages of completed builds, newest finish time first, stopped at the cutoff."""
    source = AzurePipelinesSource(client)
    cutoff = as_utc(cutoff)
    found: dict[tuple[str, int], ObservedRun] = {}
    older = 0
    token = ""
    for _page in range(3):
        suffix = "builds?statusFilter=completed&queryOrder=finishTimeDescending&%24top=100"
        if token:
            suffix += "&continuationToken=" + quote(token, safe="")
        response = await source._send(_api(org, project, _with_version(suffix)), "application/json")
        if response.status_code != 200:
            raise SourceFailure("Azure returned status " + str(response.status_code))
        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise SourceFailure("Azure returned non-JSON") from exc
        if not isinstance(payload, dict):
            raise SourceFailure("Azure returned an unexpected payload")
        batch = builds_to_runs(payload, org, project)
        if not batch:
            break
        in_scope = False
        for run in batch:
            if run.created_at < cutoff:
                older += 1
                continue
            in_scope = True
            found[(run.run_id, run.attempt)] = run
        oldest = min(run.created_at for run in batch)
        token = response.headers.get("x-ms-continuationtoken") or ""
        if oldest < cutoff or len(batch) < 100 or not token:
            break
    runs = list(found.values())
    runs.sort(key=lambda run: (run.created_at, run.run_id, run.attempt))
    return runs, older
