"""Pick 40 logs for hand labeling, spread across repos and failure buckets.

The bucket is only a sampling aid. It is stored in data/sample.jsonl and must
not be shown by the labeling CLI.
"""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = 7
SAMPLE_SIZE = 40
DEV_SIZE = 15
TEST_SIZE = 25

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
INDEX_PATH = RAW_DIR / "index.jsonl"
SAMPLE_PATH = ROOT / "data" / "sample.jsonl"

# First matching bucket wins. Infra is first so a network failure that also
# prints "FAILED" is not counted as a test failure.
BUCKET_PATTERNS = (
    (
        "infra",
        re.compile(
            r"temporary failure|could not resolve|no space left|rate limit"
            r"|timed out.{0,80}(download|install|fetch|pip|apt|npm|uv)"
            r"|(download|install|fetch|pip|apt|npm|uv).{0,80}timed out"
            r"|HTTP[/ ]50[0-9]|status code 50[0-9]"
            r"|runner has received a shutdown|lost communication with the runner",
            re.IGNORECASE,
        ),
    ),
    (
        "test",
        re.compile(r"\bFAILED\b|AssertionError|\bassert\s", re.IGNORECASE),
    ),
    (
        "build",
        re.compile(
            r"error\[E|SyntaxError|ModuleNotFoundError|ImportError|\bmypy\b|\bruff\b",
            re.IGNORECASE,
        ),
    ),
)


def load_index() -> list[dict]:
    rows = []
    for line in INDEX_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def bucket_for(text: str) -> str:
    for name, pattern in BUCKET_PATTERNS:
        if pattern.search(text):
            return name
    return "other"


def assign_buckets(rows: list[dict]) -> list[dict]:
    assigned = []
    for row in rows:
        path = RAW_DIR / f"{row['id']}.txt"
        text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        assigned.append({**row, "bucket": bucket_for(text)})
    return assigned


def select(rows: list[dict], rng: random.Random) -> list[dict]:
    chosen = [row for row in rows if row["passed_on_retry"]]
    chosen_ids = {row["id"] for row in chosen}
    remaining = [row for row in rows if row["id"] not in chosen_ids]
    while len(chosen) < SAMPLE_SIZE and remaining:
        bucket_counts = Counter(row["bucket"] for row in chosen)
        buckets_left = sorted({row["bucket"] for row in remaining})
        fewest = min(bucket_counts[name] for name in buckets_left)
        tied = [name for name in buckets_left if bucket_counts[name] == fewest]
        rng.shuffle(tied)
        bucket = tied[0]
        in_bucket = [row for row in remaining if row["bucket"] == bucket]
        repo_counts = Counter(row["repo"] for row in chosen)
        repos_left = sorted({row["repo"] for row in in_bucket})
        fewest_repo = min(repo_counts[name] for name in repos_left)
        tied_repos = [name for name in repos_left if repo_counts[name] == fewest_repo]
        rng.shuffle(tied_repos)
        repo = tied_repos[0]
        pick = rng.choice([row for row in in_bucket if row["repo"] == repo])
        chosen.append(pick)
        remaining.remove(pick)
    return chosen


def split_rows(chosen: list[dict], rng: random.Random) -> None:
    by_bucket = defaultdict(list)
    for row in chosen:
        by_bucket[row["bucket"]].append(row)
    for group in by_bucket.values():
        rng.shuffle(group)

    dev: list[dict] = []
    test: list[dict] = []
    pool: list[dict] = []
    for name in sorted(by_bucket):
        group = by_bucket[name]
        if len(group) >= 2:
            dev.append(group[0])
            test.append(group[1])
            pool.extend(group[2:])
        else:
            pool.extend(group)
    rng.shuffle(pool)
    for row in pool:
        dev_full = len(dev) >= DEV_SIZE
        test_full = len(test) >= TEST_SIZE
        if dev_full:
            test.append(row)
        elif test_full or (len(dev) / DEV_SIZE) > (len(test) / TEST_SIZE):
            test.append(row)
        else:
            dev.append(row)
    for row in dev:
        row["split"] = "dev"
    for row in test:
        row["split"] = "test"


def print_counts(title: str, rows: list[dict]) -> None:
    buckets = sorted({row["bucket"] for row in rows})
    repos = sorted({row["repo"] for row in rows})
    print(title)
    header = f"{'bucket':<8}" + "".join(f"{repo.split('/')[-1]:>12}" for repo in repos) + f"{'total':>8}"
    print(header)
    for bucket in buckets:
        counts = [sum(1 for row in rows if row["bucket"] == bucket and row["repo"] == repo) for repo in repos]
        print(f"{bucket:<8}" + "".join(f"{count:>12}" for count in counts) + f"{sum(counts):>8}")
    totals = [sum(1 for row in rows if row["repo"] == repo) for repo in repos]
    print(f"{'total':<8}" + "".join(f"{count:>12}" for count in totals) + f"{len(rows):>8}")


def main() -> None:
    rows = assign_buckets(load_index())
    print_counts("all logs", rows)
    print()

    rng = random.Random(SEED)
    chosen = select(rows, rng)
    split_rows(chosen, rng)
    print_counts("sample", chosen)
    split_counts = Counter(row["split"] for row in chosen)
    print()
    print(f"split: dev={split_counts['dev']} test={split_counts['test']} seed={SEED}")
    print("buckets in each split:")
    for split in ("dev", "test"):
        counts = Counter(row["bucket"] for row in chosen if row["split"] == split)
        print(f"  {split}: " + ", ".join(f"{name}={counts[name]}" for name in sorted(counts)))

    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in chosen:
        lines.append(
            json.dumps(
                {
                    "id": row["id"],
                    "repo": row["repo"],
                    "bucket": row["bucket"],
                    "split": row["split"],
                    "passed_on_retry": row["passed_on_retry"],
                }
            )
        )
    SAMPLE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
