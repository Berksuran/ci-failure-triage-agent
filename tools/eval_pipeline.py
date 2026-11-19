"""Offline hybrid eval. Dev is for tuning. The test split stays closed.

Reads data/raw logs locally. No GitHub calls. D3 config B and one escalation
verdict per log are cached under data/eval, without the log text, so a second
run or a different threshold does not call a model again.
"""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from triage.classifier import (  # noqa: E402  imported after ROOT is on sys.path
    CRITERIA_B,
    D3_MODEL,
    D3_TIMEOUT_SECONDS,
    INSTRUCTIONS,
    ask_d3,
    compress,
)
from triage.graph import escalation_input, escalation_model_name, run_escalation  # noqa: E402

SAMPLE_PATH = ROOT / "data" / "sample.jsonl"
LABELS_PATH = ROOT / "data" / "labels.jsonl"
RAW_DIR = ROOT / "data" / "raw"
EVAL_DIR = ROOT / "data" / "eval"

SCORED = ("infra", "real_bug")
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cache_rows(path: Path, model: str) -> dict[str, dict]:
    """Last successful row per id. A cached error is not a hit, so it can be retried."""
    found: dict[str, dict] = {}
    for row in read_jsonl(path):
        if row.get("model") != model or row.get("id") is None:
            continue
        if row.get("error"):
            found.pop(row["id"], None)
            continue
        found[row["id"]] = row
    return found


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()


def estimate_tokens(text: str) -> int:
    """Rough input size. One token per four characters of the capped state."""
    return max(1, len(text) // 4)


def ratio(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{numerator / denominator:.3f} ({numerator}/{denominator})"


def llm_cache_path(split: str, model: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    return EVAL_DIR / f"pipeline_llm_{slug}_{split}.jsonl"


def d3_cache_path(split: str) -> Path:
    return EVAL_DIR / f"pipeline_d3_B_{split}.jsonl"


def prediction_of(row: dict, threshold: float | None, source: str) -> str | None:
    if source == "d3":
        label = row.get("d3_label")
    elif source == "llm":
        label = row.get("llm_label")
    elif row.get("confidence") is None:
        return None
    elif row["confidence"] >= threshold:
        label = row.get("d3_label")
    else:
        label = row.get("llm_label")
    if label in SCORED:
        return label
    return None


def accuracy(rows: list[dict], threshold: float | None, source: str) -> str:
    scored = [row for row in rows if row.get("gold") in SCORED]
    hits = 0
    kept = 0
    for row in scored:
        predicted = prediction_of(row, threshold, source)
        if predicted is None:
            continue
        kept += 1
        hits += predicted == row["gold"]
    return ratio(hits, kept)


def escalation_rate(rows: list[dict], threshold: float | None, source: str) -> str:
    usable = [row for row in rows if row.get("confidence") is not None]
    if source == "d3":
        return ratio(0, len(usable))
    if source == "llm":
        return ratio(len(usable), len(usable))
    escalated = sum(row["confidence"] < threshold for row in usable)
    return ratio(escalated, len(usable))


def token_total(rows: list[dict], threshold: float | None, source: str) -> int:
    if source == "d3":
        return 0
    total = 0
    for row in rows:
        if row.get("input_tokens") is None:
            continue
        if source == "hybrid" and (row.get("confidence") is None or row["confidence"] >= threshold):
            continue
        total += int(row["input_tokens"]) + int(row.get("output_tokens") or 0)
    return total


def print_table(rows: list[dict]) -> None:
    header = f"{'rule':<12}{'escalation rate':>20}{'accuracy':>22}{'llm tokens':>14}"
    print(header)
    print("-" * len(header))
    for threshold in THRESHOLDS:
        print(
            f"{threshold:<12.2f}"
            f"{escalation_rate(rows, threshold, 'hybrid'):>20}"
            f"{accuracy(rows, threshold, 'hybrid'):>22}"
            f"{token_total(rows, threshold, 'hybrid'):>14}"
        )
    print(
        f"{'D3-only':<12}"
        f"{escalation_rate(rows, None, 'd3'):>20}"
        f"{accuracy(rows, None, 'd3'):>22}"
        f"{token_total(rows, None, 'd3'):>14}"
    )
    print(
        f"{'LLM-only':<12}"
        f"{escalation_rate(rows, None, 'llm'):>20}"
        f"{accuracy(rows, None, 'llm'):>22}"
        f"{token_total(rows, None, 'llm'):>14}"
    )
    print()
    print("Accuracy uses infra and real_bug gold labels. Ambiguous logs are excluded.")
    print("Escalation rate counts every log with a D3 confidence, including ambiguous.")
    print("llm tokens is input plus output for the logs that rule would send to the escalation model.")
    print()
    print("ambiguous logs:")
    ambiguous = [row for row in rows if row.get("gold") == "ambiguous"]
    if not ambiguous:
        print("  none")
    for row in ambiguous:
        confidence = row.get("confidence")
        rendered = "n/a" if confidence is None else f"{confidence:.4f}"
        print(
            f"  {row['id']}  d3={row.get('d3_label')} confidence={rendered}  llm={row.get('llm_label')}"
        )


def fill_d3(split: str, selected: list[dict], texts: dict[str, str]) -> dict[str, dict]:
    path = d3_cache_path(split)
    cached = cache_rows(path, D3_MODEL)
    pending = [row for row in selected if row["id"] not in cached and row["id"] in texts]
    if not pending:
        return cached
    with httpx.Client(timeout=D3_TIMEOUT_SECONDS) as client:
        for index, row in enumerate(pending, start=1):
            state = compress(texts[row["id"]])
            answer, error, latency = ask_d3(client, state, INSTRUCTIONS, CRITERIA_B)
            record = {
                "id": row["id"],
                "model": D3_MODEL,
                "config": "B",
                "prediction": None if answer is None else answer.get("choice"),
                "probabilities": None if answer is None else answer.get("probabilities"),
                "confidence": None if answer is None else answer.get("confidence"),
                "latency_ms": round(latency or 0, 1),
                "input_chars": len(state),
                "error": error,
            }
            append_jsonl(path, record)
            if not error and record["prediction"] in CRITERIA_B and isinstance(record["confidence"], (int, float)):
                cached[row["id"]] = record
            print(
                f"[d3 {index}/{len(pending)}] {row['id']} {record['prediction']} {record['latency_ms']:.0f}ms",
                flush=True,
            )
    return cached


async def fill_llm(split: str, model: str, selected: list[dict], texts: dict[str, str], cached: dict[str, dict]) -> dict[str, dict]:
    path = llm_cache_path(split, model)
    pending = [row for row in selected if row["id"] not in cached and row["id"] in texts]
    for index, row in enumerate(pending, start=1):
        raw = texts[row["id"]]
        try:
            verdict, tokens = await run_escalation(raw)
            record = {
                "id": row["id"],
                "model": model,
                "label": verdict.label,
                "reasoning": verdict.reasoning,
                "suggested_action": verdict.suggested_action,
                "input_tokens": tokens["input_tokens"],
                "output_tokens": tokens["output_tokens"],
                "input_chars": len(escalation_input(raw)),
                "error": None,
            }
        except Exception as exc:
            record = {
                "id": row["id"],
                "model": model,
                "label": None,
                "reasoning": None,
                "suggested_action": None,
                "input_tokens": None,
                "output_tokens": None,
                "input_chars": len(escalation_input(raw)),
                "error": type(exc).__name__ + ": " + str(exc)[:300],
            }
        append_jsonl(path, record)
        if record["error"] is None:
            cached[row["id"]] = record
        print(
            f"[llm {index}/{len(pending)}] {row['id']} {record['label']} "
            f"in={record['input_tokens']} out={record['output_tokens']}",
            flush=True,
        )
    return cached


def joined_rows(selected: list[dict], labels: dict[str, str], d3_rows: dict[str, dict], llm_rows: dict[str, dict]) -> list[dict]:
    rows = []
    for sample in selected:
        identity = sample["id"]
        d3 = d3_rows.get(identity) or {}
        llm = llm_rows.get(identity) or {}
        rows.append(
            {
                "id": identity,
                "gold": labels.get(identity),
                "d3_label": d3.get("prediction"),
                "confidence": d3.get("confidence"),
                "llm_label": llm.get("label"),
                "input_tokens": llm.get("input_tokens"),
                "output_tokens": llm.get("output_tokens"),
                "d3_error": d3.get("error"),
                "llm_error": llm.get("error"),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--yes", action="store_true", help="Allow the uncached escalation calls.")
    parser.add_argument(
        "--i-am-done-tuning",
        action="store_true",
        help="Required to run the test split.",
    )
    args = parser.parse_args()
    if args.split == "test" and not args.i_am_done_tuning:
        raise SystemExit("Refusing to run the test split. Pass --i-am-done-tuning when tuning is finished.")

    labels = {row["id"]: row["label"] for row in read_jsonl(LABELS_PATH)}
    selected = [row for row in read_jsonl(SAMPLE_PATH) if row.get("split") == args.split]
    if not selected:
        raise SystemExit(f"No sample rows for split {args.split}.")

    model = escalation_model_name()
    texts: dict[str, str] = {}
    missing: list[str] = []
    for row in selected:
        path = RAW_DIR / f"{row['id']}.txt"
        if not path.exists():
            missing.append(row["id"])
            continue
        texts[row["id"]] = path.read_text(encoding="utf-8", errors="replace")

    llm_cached = cache_rows(llm_cache_path(args.split, model), model)
    pending = [row["id"] for row in selected if row["id"] in texts and row["id"] not in llm_cached]
    estimated = sum(estimate_tokens(escalation_input(texts[identity])) for identity in pending)
    print(f"escalation model: {model}")
    print(f"cached LLM results: {len(llm_cached)}")
    print(f"LLM calls required: {len(pending)}")
    print(
        "estimated input tokens: "
        + str(estimated)
        + " (character length / 4 of the compressed state, capped at 60000)"
    )
    if missing:
        print("missing logs: " + ", ".join(missing))
    if pending and not args.yes:
        raise SystemExit("Refusing to call the escalation model without --yes.")

    d3_rows = fill_d3(args.split, selected, texts)
    llm_rows = asyncio.run(fill_llm(args.split, model, selected, texts, llm_cached))
    rows = joined_rows(selected, labels, d3_rows, llm_rows)
    print()
    print(f"split {args.split}  logs={len(selected)}  d3={len(d3_rows)}  llm={len(llm_rows)}")
    print_table(rows)
    failed = [row for row in rows if row["d3_error"] or row["llm_error"] or row["id"] in missing]
    if failed:
        print()
        print("failures:")
        for row in failed:
            print(f"  {row['id']}  d3={row['d3_error']}  llm={row['llm_error']}")


if __name__ == "__main__":
    main()
