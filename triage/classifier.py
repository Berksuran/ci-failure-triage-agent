"""Log compression and the D3 config B call.

Shared by the dev eval and the triage graph so both send the same question.
"""

import json
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

D3_API_KEY = os.getenv("D3_API_KEY")
D3_BASE_URL = os.getenv("D3_BASE_URL", "https://decision.vllm-sr.ai")
D3_MODEL = os.getenv("D3_MODEL", "vllm-sr/d3-ultra")
# Service limit is 35s including the wait. Stay above that so a 504 can arrive.
D3_TIMEOUT_SECONDS = 45.0

# d3-ultra allows 131072 state characters. The token estimate is about one
# byte per character plus the question, so 120000 leaves room for the question.
MAX_STATE_CHARS = 120_000
PER_JOB_LINES = 20
MAX_ERROR_LINES = 80
ERROR_WORDS = (
    "error",
    "failed",
    "exception",
    "timeout",
    "traceback",
    "temporary failure",
    "could not resolve",
    "no space left",
    "rate limit",
)

INSTRUCTIONS = "Why did this CI run fail? Choose the single best label."
CRITERIA_B = {
    "infra": (
        "Environment failure unrelated to the code under test: "
        "a package or apt download failure, DNS, no space left, "
        "a lost runner, a registry 5xx, or a rate limit"
    ),
    "real_bug": (
        "A consistent failure attributable to the code change: "
        "a deterministic assertion failure, a build, lint, or type error, "
        "or an import error"
    ),
}


def compress(text: str) -> str:
    jobs: dict[str, list[str]] = {}
    order: list[str] = []
    extras: list[tuple[str, str]] = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            job, message = parts[0], "\t".join(parts[2:])
        elif len(parts) == 2:
            job, message = parts[0], parts[1]
        else:
            job, message = "(no job)", line
        if job not in jobs:
            jobs[job] = []
            order.append(job)
        jobs[job].append(message)
        lowered = message.lower()
        if any(word in lowered for word in ERROR_WORDS):
            extras.append((job, message))

    kept: list[str] = []
    tail_set: set[tuple[str, str]] = set()
    for job in order:
        tail = jobs[job][-PER_JOB_LINES:]
        tail_set.update((job, message) for message in tail)
        kept.append(f"## {job}")
        kept.extend(tail)
    earlier = [f"{job}: {message}" for job, message in extras if (job, message) not in tail_set]
    if earlier:
        kept.append("## earlier error lines")
        kept.extend(earlier[-MAX_ERROR_LINES:])
    body = "\n".join(kept)
    if len(body) > MAX_STATE_CHARS:
        body = body[-MAX_STATE_CHARS:]
    return body


def join_job_logs(job_logs: dict[str, str]) -> str:
    """Build the tab-separated text compress() already expects from eval files.

    Job names come from the Actions API. Each log line is appended as data.
    """
    rows: list[str] = []
    for job, text in job_logs.items():
        for line in text.splitlines():
            rows.append(job + "\tlog\t" + line)
    return "\n".join(rows)


def relevant_lines(job_logs: dict[str, str], limit: int = 5) -> list[str]:
    """Last lines that match the same error words compress() keeps, else the tail."""
    matched: list[str] = []
    tail: list[str] = []
    for job, text in job_logs.items():
        for line in text.splitlines():
            clean = " ".join(line.replace("\ufeff", "").split())
            if not clean:
                continue
            shown = job + ": " + clean
            tail.append(shown)
            if any(word in clean.lower() for word in ERROR_WORDS):
                matched.append(shown)
    chosen = matched[-limit:] if matched else tail[-limit:]
    if len(chosen) < limit:
        for line in reversed(tail):
            if line in chosen:
                continue
            chosen.insert(0, line)
            if len(chosen) == limit:
                break
    return chosen[-limit:]


def ask_d3(
    client: httpx.Client,
    state: str,
    instructions: str,
    criteria: dict[str, str],
) -> tuple[dict | None, str | None, float]:
    if not D3_API_KEY:
        return None, "D3_API_KEY is not set. Add it to .env.", 0.0
    body = {
        "model": D3_MODEL,
        "state": state,
        "questions": {
            "cause": {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        },
    }
    started = time.perf_counter()
    try:
        response = client.post(
            f"{D3_BASE_URL}/v1/systemone",
            json=body,
            headers={"Authorization": f"Bearer {D3_API_KEY}"},
        )
    except httpx.TimeoutException:
        elapsed = (time.perf_counter() - started) * 1000
        return None, f"D3 did not answer within {D3_TIMEOUT_SECONDS}s", elapsed
    elapsed = (time.perf_counter() - started) * 1000
    if response.status_code != 200:
        return None, f"HTTP {response.status_code}: {response.text[:300]}", elapsed
    try:
        answer = response.json()["answers"]["cause"]
        prediction = answer["choice"]
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        return None, f"unexpected response: {exc}", elapsed
    if prediction not in criteria:
        return None, f"unexpected label: {prediction}", elapsed
    return answer, None, elapsed
