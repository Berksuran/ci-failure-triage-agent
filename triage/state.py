from typing import Annotated, TypedDict

from triage.events import FailureEvent


def add_timings(left: dict[str, float] | None, right: dict[str, float] | None) -> dict[str, float]:
    """Keep every node's seconds. A plain dict field would keep only the latest write."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class LlmVerdict(TypedDict):
    label: str
    key_lines: list[str]
    reasoning: str
    suggested_action: str


class TokenUsage(TypedDict):
    input_tokens: int
    output_tokens: int


class TriageState(TypedDict, total=False):
    """Shared triage bag. run_ref is an opaque locator. Nodes read the event."""

    run_ref: str
    event: FailureEvent
    d3_label: str
    label: str
    probabilities: dict[str, float]
    confidence: float
    llm_verdict: LlmVerdict
    token_usage: TokenUsage
    final_label: str
    decided_by: str
    reason: str
    disagreement: bool
    report: str
    notification: str
    error: str
    timings: Annotated[dict[str, float], add_timings]
