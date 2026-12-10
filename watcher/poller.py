"""List completed GitHub Actions runs for the watcher.

The tool arguments are fixed here. Conclusion and created time are not
parameters of list_workflow_runs, so both are applied to the rows that come
back. A row's log text is never read and never forwarded.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

from triage.sources.github_actions import _call_json

PAGE_SIZE = 100
MAX_PAGES = 10


class PollError(Exception):
    """The run list could not be read. The watcher opens a new session."""


def as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def parse_time(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return as_utc(parsed)


@dataclass(frozen=True)
class ObservedRun:
    owner: str
    name: str
    run_id: str
    attempt: int
    status: str
    conclusion: str
    created_at: datetime
    updated_at: datetime
    repo_key: str = ""

    @property
    def slug(self) -> str:
        """Storage key. Azure rows set repo_key so they cannot collide with owner/repo."""
        if self.repo_key:
            return self.repo_key
        return self.owner + "/" + self.name


def list_arguments(owner: str, name: str, page: int) -> dict:
    """Arguments for one completed-run page. Conclusion is intentionally absent."""
    return {
        "method": "list_workflow_runs",
        "owner": owner,
        "repo": name,
        "page": page,
        "perPage": PAGE_SIZE,
        "workflow_runs_filter": {"status": "completed"},
    }


def parse_runs(payload: dict, owner: str, name: str) -> list[ObservedRun]:
    """Turn one list payload into completed runs. Malformed rows are dropped."""
    raw = payload.get("workflow_runs")
    if not isinstance(raw, list):
        return []
    runs: list[ObservedRun] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        run_id = item.get("id")
        attempt = item.get("run_attempt")
        status = item.get("status")
        if isinstance(run_id, bool) or not isinstance(run_id, int):
            continue
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            continue
        if not isinstance(status, str) or status != "completed":
            continue
        created = parse_time(item.get("created_at"))
        updated = parse_time(item.get("updated_at"))
        if created is None or updated is None:
            continue
        conclusion = item.get("conclusion")
        if not isinstance(conclusion, str):
            conclusion = ""
        runs.append(
            ObservedRun(
                owner=owner,
                name=name,
                run_id=str(run_id),
                attempt=attempt,
                status=status,
                conclusion=conclusion,
                created_at=created,
                updated_at=updated,
            )
        )
    return runs


async def list_completed_runs(session, owner: str, name: str, cutoff: datetime) -> tuple[list[ObservedRun], int]:
    """Pages of completed runs created at or after the cutoff.

    GitHub returns newest first. Paging stops after a full page that is entirely
    older than the cutoff, or after MAX_PAGES. The returned count is how many
    older rows were seen on the pages that were read.
    """
    cutoff = as_utc(cutoff)
    found: dict[tuple[str, int], ObservedRun] = {}
    older = 0
    for page in range(1, MAX_PAGES + 1):
        payload, error = await _call_json(session, "actions_list", list_arguments(owner, name, page), 60)
        if error or payload is None:
            raise PollError(error or "empty workflow run list")
        batch = parse_runs(payload, owner, name)
        if not batch:
            break
        in_scope = False
        for run in batch:
            if run.created_at < cutoff:
                older += 1
                continue
            in_scope = True
            found[(run.run_id, run.attempt)] = run
        if len(batch) < PAGE_SIZE or not in_scope:
            break
    runs = list(found.values())
    runs.sort(key=lambda run: (run.created_at, run.run_id, run.attempt))
    return runs, older


async def list_azure_completed_runs(client, org: str, project: str, cutoff: datetime) -> tuple[list[ObservedRun], int]:
    """Completed Azure builds. The HTTP calls live in the Azure adapter."""
    from triage.sources.azure_pipelines import list_completed_builds

    return await list_completed_builds(client, org, project, cutoff)
