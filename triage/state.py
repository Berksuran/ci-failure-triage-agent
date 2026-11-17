from typing import Annotated, TypedDict


def add_timings(left: dict[str, float] | None, right: dict[str, float] | None) -> dict[str, float]:
    """Keep every node's seconds. A plain dict field would keep only the latest write."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class RunRef(TypedDict):
    owner: str
    repo: str
    run_id: int


class TriageState(TypedDict, total=False):
    """Shared triage bag. A node returns only the keys it changes.

    error is set when fetch or classify cannot continue. timings uses a reducer
    so fetch_logs and classify both survive into the report.
    """

    run_ref: RunRef
    job_logs: dict[str, str]
    label: str
    probabilities: dict[str, float]
    confidence: float
    report: str
    error: str
    fetch_note: str
    timings: Annotated[dict[str, float], add_timings]
