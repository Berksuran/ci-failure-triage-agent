"""A failed CI run, with no vendor types in the fields.

Azure Pipelines can fill the same object later. passed_on_retry lives on the
event because each CI system exposes retries differently, and the graph should
not learn those shapes.
"""

from dataclasses import dataclass, field


@dataclass
class AttemptInfo:
    attempts: list[int]
    passed_on_retry: bool
    history_complete: bool
    note: str


@dataclass
class FailureEvent:
    source: str
    repo: str
    run_id: str
    run_url: str
    ref: str
    sha: str
    workflow: str
    job_logs: dict[str, str]
    attempts: AttemptInfo
    fetch_note: str = ""
    redactions: dict[str, int] = field(default_factory=dict)
