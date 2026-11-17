"""Download failed GitHub Actions logs into data/raw/.

Uses the GitHub CLI (`gh`) through subprocess. One process per API call,
with a short pause between calls.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Three repos, 40 failed runs each, lands near the 100-150 log target.
# pip was left out: many of its recent failures are PR Checklist, not tests.
REPOS = ["astral-sh/uv", "pytest-dev/pytest", "pypa/setuptools"]
RUNS_PER_REPO = 40
# How many recent runs to scan for "attempt 1 failed, a later attempt passed".
RETRY_SCAN = 80
# Keep the last N lines of each job. The real error is near the end of its job,
# not necessarily near the end of the concatenated log.
MAX_LINES_PER_JOB = 200
SLEEP_SECONDS = 0.5

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "raw"
LIST_FIELDS = "databaseId,attempt,conclusion,createdAt,event,headBranch,url,workflowName"
GH = ""

stats = {
    "saved": 0,
    "by_repo": {repo: 0 for repo in REPOS},
    "skipped_expired": 0,
    "skipped_empty": 0,
    "skipped_other": 0,
    "passed_on_retry": 0,
    "lines": [],
    "chars": [],
}


def gh(args: list[str]) -> subprocess.CompletedProcess[str]:
    time.sleep(SLEEP_SECONDS)
    proc = subprocess.run(
        [GH, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    message = f"{proc.stderr}\n{proc.stdout}"
    lowered = message.lower()
    if proc.returncode != 0 and (
        "rate limit" in lowered or "HTTP 403" in message or "HTTP 429" in message
    ):
        write_index()
        raise SystemExit(f"GitHub rate limit. Stopped so the quota can recover.\n{message.strip()}")
    return proc


def truncate_per_job(text: str) -> tuple[str, int, int]:
    lines = text.splitlines()
    groups: dict[str, list[str]] = {}
    order: list[str] = []
    for line in lines:
        job = line.split("\t", 1)[0] if "\t" in line else ""
        if job not in groups:
            groups[job] = []
            order.append(job)
        groups[job].append(line)
    kept: list[str] = []
    for job in order:
        kept.extend(groups[job][-MAX_LINES_PER_JOB:])
    body = "\n".join(kept)
    if body:
        body += "\n"
    return body, len(lines), len(kept)


def fetch_log(repo: str, run_id: int, attempt: int) -> tuple[str, str | None]:
    """Return (text, skip_reason). skip_reason is None when the log is usable."""
    proc = gh(["run", "view", str(run_id), "-R", repo, "--log-failed", "--attempt", str(attempt)])
    if proc.returncode != 0:
        if "HTTP 410" in proc.stderr or "HTTP 410" in proc.stdout:
            return "", "expired"
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        return "", f"other: {detail[0] if detail else 'gh run view failed'}"
    if not proc.stdout.strip():
        return "", "empty"
    return proc.stdout, None


def note_skip(reason: str) -> None:
    if reason == "expired":
        stats["skipped_expired"] += 1
    elif reason == "empty":
        stats["skipped_empty"] += 1
    else:
        stats["skipped_other"] += 1


records: list[dict] = []


def save_log(repo: str, run: dict, attempt: int, passed_on_retry: bool) -> None:
    run_id = run["databaseId"]
    text, reason = fetch_log(repo, run_id, attempt)
    if reason:
        note_skip(reason)
        print(f"  skip {repo} {run_id} attempt {attempt}: {reason}")
        return
    body, original, kept = truncate_per_job(text)
    owner, name = repo.split("/", 1)
    slug = f"{owner}__{name}__{run_id}"
    (OUT_DIR / f"{slug}.txt").write_text(body, encoding="utf-8")
    records.append(
        {
            "id": slug,
            "repo": repo,
            "run_id": run_id,
            "run_attempt": attempt,
            "workflow_name": run.get("workflowName"),
            "event": run.get("event"),
            "branch": run.get("headBranch"),
            "created_at": run.get("createdAt"),
            "url": run.get("url"),
            "lines_kept": kept,
            "original_lines": original,
            "passed_on_retry": passed_on_retry,
        }
    )
    stats["saved"] += 1
    stats["by_repo"][repo] += 1
    stats["lines"].append(kept)
    stats["chars"].append(len(body))
    if passed_on_retry:
        stats["passed_on_retry"] += 1
    print(f"  saved {slug} attempt {attempt} lines {original} -> {kept} retry={passed_on_retry}")


def write_index() -> None:
    path = OUT_DIR / "index.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


def list_runs(repo: str, limit: int, status: str | None) -> list[dict]:
    args = ["run", "list", "-R", repo, "-L", str(limit), "--json", LIST_FIELDS]
    if status:
        args.extend(["-s", status])
    proc = gh(args)
    if proc.returncode != 0:
        write_index()
        raise SystemExit(f"Could not list runs for {repo}.\n{proc.stderr.strip()}")
    return json.loads(proc.stdout)


def attempt_conclusion(repo: str, run_id: int, attempt: int) -> str | None:
    proc = gh(["api", f"repos/{repo}/actions/runs/{run_id}/attempts/{attempt}", "--jq", ".conclusion"])
    if proc.returncode != 0:
        return None
    return proc.stdout.strip().strip('"')


def collect_repo(repo: str) -> None:
    print(f"\n== {repo} failed runs ==")
    seen: set[int] = set()
    for run in list_runs(repo, RUNS_PER_REPO, "failure"):
        run_id = run["databaseId"]
        seen.add(run_id)
        save_log(repo, run, run["attempt"], passed_on_retry=False)

    print(f"\n== {repo} passed on retry ==")
    for run in list_runs(repo, RETRY_SCAN, None):
        run_id = run["databaseId"]
        if run_id in seen or run["attempt"] < 2 or run["conclusion"] != "success":
            continue
        first = attempt_conclusion(repo, run_id, 1)
        if first != "failure":
            print(f"  not a first-attempt failure: {run_id} attempt1={first}")
            continue
        seen.add(run_id)
        save_log(repo, run, 1, passed_on_retry=True)


def main() -> None:
    global GH
    sys.stdout.reconfigure(line_buffering=True)
    found = shutil.which("gh")
    if not found:
        raise SystemExit("gh was not found on PATH. Open a new terminal after installing GitHub CLI.")
    GH = found
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for repo in REPOS:
        collect_repo(repo)
    write_index()

    lines = stats["lines"] or [0]
    chars = stats["chars"] or [0]
    print("\n== summary ==")
    print(f"saved: {stats['saved']}")
    for repo, count in stats["by_repo"].items():
        print(f"  {repo}: {count}")
    print(f"skipped expired (HTTP 410): {stats['skipped_expired']}")
    print(f"skipped empty: {stats['skipped_empty']}")
    print(f"skipped other: {stats['skipped_other']}")
    print(f"passed_on_retry: {stats['passed_on_retry']}")
    print(f"lines kept: avg {sum(lines) / len(lines):.0f}, max {max(lines)}")
    print(f"chars kept: avg {sum(chars) / len(chars):.0f}, max {max(chars)}")


if __name__ == "__main__":
    sys.exit(main())
