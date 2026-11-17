"""Compare hand labels with the hidden sampling fields.

The hint is a reminder to look again. It is not a wrong label.
"""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PATH = ROOT / "data" / "sample.jsonl"
LABELS_PATH = ROOT / "data" / "labels.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    sample = read_jsonl(SAMPLE_PATH)
    if not sample:
        raise SystemExit("data/sample.jsonl is missing. Run tools/select_sample.py first.")
    labels = {}
    for row in read_jsonl(LABELS_PATH):
        labels[row["id"]] = row

    print(f"{'id':<42} {'label':<10} {'bucket':<8} {'retry':<6} hint")
    hints = 0
    for row in sample:
        label = labels.get(row["id"], {}).get("label", "-")
        retry = "yes" if row["passed_on_retry"] else "no"
        hint = ""
        if row["passed_on_retry"] and label not in {"flaky", "infra", "-"}:
            hint = "[CHECK] passed on retry, label is not flaky or infra"
            hints += 1
        print(f"{row['id']:<42} {label:<10} {row['bucket']:<8} {retry:<6} {hint}")

    print()
    print(f"labeled {len(labels)} of {len(sample)}. Check hints: {hints}.")
    print("label counts per split:")
    for split in ("dev", "test"):
        counts = Counter(
            labels[row["id"]]["label"]
            for row in sample
            if row["split"] == split and row["id"] in labels
        )
        unlabeled = sum(1 for row in sample if row["split"] == split and row["id"] not in labels)
        body = ", ".join(f"{name}={counts[name]}" for name in sorted(counts)) or "none yet"
        print(f"  {split}: {body}; unlabeled={unlabeled}")


if __name__ == "__main__":
    main()
