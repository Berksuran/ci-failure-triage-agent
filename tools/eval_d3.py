"""Score D3 on labeled CI logs. Tune on dev. The test split is a final measurement.

Does not import the graph. Compression and the Decision API call live in triage.classifier.
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from triage.classifier import (  # imported after ROOT is on sys.path
    CRITERIA_B,
    D3_API_KEY,
    D3_MODEL,
    D3_TIMEOUT_SECONDS,
    INSTRUCTIONS,
    ask_d3,
    compress,
)

SAMPLE_PATH = ROOT / "data" / "sample.jsonl"
LABELS_PATH = ROOT / "data" / "labels.jsonl"
RAW_DIR = ROOT / "data" / "raw"
EVAL_DIR = ROOT / "data" / "eval"

SCORED = ("infra", "real_bug")

CONFIGS = {
    "A": {
        "instructions": INSTRUCTIONS,
        "criteria": {
            "infra": CRITERIA_B["infra"],
            "flaky": (
                "Tests ran, but the result looks non-deterministic: "
                "timeouts, races, or order dependence"
            ),
            "real_bug": CRITERIA_B["real_bug"],
        },
    },
    "B": {
        "instructions": INSTRUCTIONS,
        "criteria": CRITERIA_B,
    },
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ratio(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{numerator / denominator:.3f} ({numerator}/{denominator})"


def report(rows: list[dict], config_name: str) -> None:
    scored = [row for row in rows if row["gold"] in SCORED and row["prediction"]]
    failed = [row for row in rows if row["error"]]
    labels = list(CONFIGS[config_name]["criteria"])
    print(f"config {config_name}  scored={len(scored)}  api_failures={len(failed)}  model={D3_MODEL}")
    if failed:
        for row in failed:
            print(f"  failure {row['id']}: {row['error']}")

    correct = [row for row in scored if row["prediction"] == row["gold"]]
    accuracy = ratio(len(correct), len(scored))
    print(f"accuracy on infra/real_bug: {accuracy}")

    print("per class:")
    for label in SCORED:
        tp = sum(row["gold"] == label and row["prediction"] == label for row in scored)
        fp = sum(row["gold"] != label and row["prediction"] == label for row in scored)
        fn = sum(row["gold"] == label and row["prediction"] != label for row in scored)
        print(f"  {label:<8} precision {ratio(tp, tp + fp)}  recall {ratio(tp, tp + fn)}")

    print("confusion (rows are gold, columns are D3):")
    header = f"{'gold':<10}" + "".join(f"{label:>10}" for label in labels)
    print(header)
    for gold in SCORED:
        cells = [sum(row["gold"] == gold and row["prediction"] == label for row in scored) for label in labels]
        print(f"{gold:<10}" + "".join(f"{cell:>10}" for cell in cells))

    latencies = [row["latency_ms"] for row in rows if row["prediction"]]
    if latencies:
        print(f"mean latency: {sum(latencies) / len(latencies):.0f} ms")
    wrong = [row for row in scored if row["prediction"] != row["gold"]]
    print(f"mean confidence correct: {_mean_confidence(correct)}")
    print(f"mean confidence wrong:   {_mean_confidence(wrong)}")

    print("baselines on the same infra/real_bug rows:")
    print(f"  majority: {majority_accuracy(scored)}")
    print(f"  regex bucket: {regex_accuracy(scored)}")

    print("ambiguous logs (not in the accuracy):")
    ambiguous = [row for row in rows if row["gold"] == "ambiguous"]
    if not ambiguous:
        print("  none")
    for row in ambiguous:
        print(f"  {row['id']}  d3={row['prediction']}  confidence={_fmt_confidence(row)}")
    if ambiguous:
        print(f"  mean confidence of ambiguous: {_mean_confidence([row for row in ambiguous if row['prediction']])}")

    print("misclassified ids:")
    if not wrong:
        print("  none")
    for row in wrong:
        print(f"  {row['id']}  gold={row['gold']}  d3={row['prediction']}  confidence={row['confidence']:.4f}")


def _fmt_confidence(row: dict) -> str:
    if row["confidence"] is None:
        return "n/a"
    return f"{row['confidence']:.4f}"


def _mean_confidence(rows: list[dict]) -> str:
    values = [row["confidence"] for row in rows if row["confidence"] is not None]
    if not values:
        return "n/a"
    return f"{sum(values) / len(values):.4f}"


def majority_accuracy(scored: list[dict]) -> str:
    if not scored:
        return "n/a"
    counts = Counter(row["gold"] for row in scored)
    majority = counts.most_common(1)[0][0]
    hits = sum(row["gold"] == majority for row in scored)
    return f"always {majority}: {ratio(hits, len(scored))}"


def regex_accuracy(scored: list[dict]) -> str:
    if not scored:
        return "n/a"
    hits = 0
    for row in scored:
        predicted = "infra" if row["bucket"] == "infra" else "real_bug"
        hits += predicted == row["gold"]
    return f"infra bucket -> infra, else real_bug: {ratio(hits, len(scored))}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--split", default="dev", choices=("dev", "test", "all"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.split == "test":
        print("Reminder: the test split is for a final measurement, not for tuning.")
    if not D3_API_KEY:
        raise SystemExit("D3_API_KEY is not set. Add it to .env.")

    labels = {row["id"]: row["label"] for row in read_jsonl(LABELS_PATH)}
    selected = [row for row in read_jsonl(SAMPLE_PATH) if args.split == "all" or row["split"] == args.split]
    if args.limit is not None:
        selected = selected[: args.limit]
    if not selected:
        raise SystemExit(f"No sample rows for split {args.split}.")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out_path = EVAL_DIR / f"{args.config}_{args.split}_{stamp}.jsonl"
    results = []
    with httpx.Client(timeout=D3_TIMEOUT_SECONDS) as client, out_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(selected, start=1):
            log_path = RAW_DIR / f"{row['id']}.txt"
            if not log_path.exists():
                record = _record(row, labels, None, None, 0, f"missing log {log_path.name}")
            else:
                state = compress(log_path.read_text(encoding="utf-8", errors="replace"))
                config = CONFIGS[args.config]
                answer, error, latency = ask_d3(client, state, config["instructions"], config["criteria"])
                record = _record(row, labels, answer, latency, len(state), error)
            results.append(record)
            saved = {key: record[key] for key in ("id", "prediction", "probabilities", "confidence", "latency_ms", "input_chars", "error")}
            handle.write(json.dumps(saved) + "\n")
            handle.flush()
            print(f"[{index}/{len(selected)}] {record['id']} d3={record['prediction']} {record['latency_ms']:.0f}ms", flush=True)

    print()
    print(f"wrote {out_path}")
    report(results, args.config)


def _record(row: dict, labels: dict[str, str], answer: dict | None, latency: float | None, chars: int, error: str | None) -> dict:
    return {
        "id": row["id"],
        "prediction": None if answer is None else answer.get("choice"),
        "probabilities": None if answer is None else answer.get("probabilities"),
        "confidence": None if answer is None else answer.get("confidence"),
        "latency_ms": round(latency or 0, 1),
        "input_chars": chars,
        "error": error,
        "gold": labels.get(row["id"]),
        "bucket": row["bucket"],
    }


if __name__ == "__main__":
    main()
