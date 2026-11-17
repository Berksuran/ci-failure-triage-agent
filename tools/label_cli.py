"""Blind labeling. Shows the log, not the bucket, the retry flag, or the split.

Type one letter and press Enter. Progress is one flushed line per label, so
stopping with q or Ctrl+C keeps what you already saved.
"""

import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

from select_sample import SEED

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
INDEX_PATH = RAW_DIR / "index.jsonl"
SAMPLE_PATH = ROOT / "data" / "sample.jsonl"
LABELS_PATH = ROOT / "data" / "labels.jsonl"

LABELS = {
    "i": "infra",
    "f": "flaky",
    "b": "real_bug",
    "a": "ambiguous",
}
ERROR_WORDS = ("error", "failed", "exception", "timeout", "traceback")
TAIL_LINES = 15
FULL_TAIL_LINES = 200
LINE_WIDTH = 200


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def trim(text: str) -> str:
    text = text.replace("\t", " ")
    if len(text) <= LINE_WIDTH:
        return text
    return text[: LINE_WIDTH - 3] + "..."


def job_message(line: str) -> tuple[str, str]:
    parts = line.split("\t")
    if len(parts) >= 3:
        return parts[0], "\t".join(parts[2:])
    if len(parts) == 2:
        return parts[0], parts[1]
    return "(no job)", line


def compact_view(text: str) -> str:
    jobs: dict[str, list[str]] = {}
    order: list[str] = []
    messages: list[tuple[str, str]] = []
    for line in text.splitlines():
        job, message = job_message(line)
        if job not in jobs:
            jobs[job] = []
            order.append(job)
        jobs[job].append(message)
        messages.append((job, message))

    blocks = []
    shown: set[tuple[str, str]] = set()
    for job in order:
        tail = jobs[job][-TAIL_LINES:]
        shown.update((job, message) for message in tail)
        body = "\n".join(f"  {trim(message)}" for message in tail)
        blocks.append(f"--- {job} (last {len(tail)} lines) ---\n{body}")

    matches = []
    for job, message in messages:
        lowered = message.lower()
        if any(word in lowered for word in ERROR_WORDS) and (job, message) not in shown:
            matches.append(f"  [{job}] {trim(message)}")
    if len(matches) > 10:
        matches = matches[-10:]
    if matches:
        blocks.append("--- error lines not in the tails above ---\n" + "\n".join(matches))
    return "\n\n".join(blocks)


def full_tail(text: str) -> str:
    lines = text.splitlines()[-FULL_TAIL_LINES:]
    return "\n".join(trim(job_message(line)[1]) for line in lines)


def append_label(row: dict) -> None:
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LABELS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return "q"


def main() -> None:
    sample = read_jsonl(SAMPLE_PATH)
    if not sample:
        raise SystemExit("data/sample.jsonl is missing. Run tools/select_sample.py first.")
    index = {row["id"]: row for row in read_jsonl(INDEX_PATH)}
    labeled = {row["id"] for row in read_jsonl(LABELS_PATH)}

    order = [row["id"] for row in sample]
    random.Random(SEED).shuffle(order)
    pending = [log_id for log_id in order if log_id not in labeled]
    print(f"{len(pending)} unlabeled of {len(sample)}. Already labeled: {len(labeled)}.")
    print("Keys: i infra, f flaky, b real_bug, a ambiguous, s skip, q quit, t full tail.")

    for number, log_id in enumerate(pending, start=1):
        meta = index[log_id]
        text = (RAW_DIR / f"{log_id}.txt").read_text(encoding="utf-8", errors="replace")
        print()
        print("=" * 70)
        print(f"[{number}/{len(pending)}] {log_id}")
        print(f"repo: {meta['repo']}")
        print(f"workflow: {meta.get('workflow_name')}")
        print(f"event: {meta.get('event')}    branch: {meta.get('branch')}")
        print(compact_view(text))

        choice = ""
        while choice not in LABELS and choice not in {"s", "q"}:
            choice = ask("\nlabel [i/f/b/a/s/q], or t for the last 200 lines: ")
            if choice == "t":
                print(full_tail(text))
                choice = ""
        if choice == "q":
            print("Stopped. Labels already written are in data/labels.jsonl.")
            return
        if choice == "s":
            print("Skipped. This log will show up again next time.")
            continue
        note = ask("note (Enter to skip): ")
        append_label(
            {
                "id": log_id,
                "label": LABELS[choice],
                "note": note,
                "labeled_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        print(f"saved {LABELS[choice]}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Labels already written were flushed to data/labels.jsonl.")
