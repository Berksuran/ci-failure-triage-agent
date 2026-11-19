"""SQLite memory for one watcher mode.

Dry-run and --send use different files, so a dry-run notification cannot
satisfy a later send session. Each file keeps its own cutoff, lease, and
hourly counters.
"""

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

STATUSES = frozenset(("seen", "triaged", "notified", "failed", "skipped"))


def as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def iso(value: datetime) -> str:
    """UTC timestamp that sorts in time order as text."""
    return as_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    return as_utc(parsed)


def state_path(root: Path, send: bool) -> Path:
    name = "state.send.sqlite" if send else "state.dry.sqlite"
    return root / "data" / name


@dataclass
class RunRow:
    repo: str
    run_id: str
    attempt: int
    status: str
    conclusion: str
    label: str
    decided_by: str
    slack_ts: str
    github_created_at: str
    github_updated_at: str
    first_seen_at: str
    updated_at: str
    notified_at: str
    retry_count: int
    last_error: str


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.send = False
        self.cutoff = as_utc(datetime.now(timezone.utc))
        # isolation_level None makes one statement its own transaction, so an
        # explicit BEGIN IMMEDIATE is the only multi-step lock.
        self._conn = sqlite3.connect(path, isolation_level=None, timeout=5)
        self._conn.execute("PRAGMA journal_mode=DELETE")
        self._migrate()

    @classmethod
    def open(
        cls,
        root: Path,
        *,
        send: bool,
        now: datetime,
        since: datetime | None = None,
    ) -> "Store":
        store = cls(state_path(root, send))
        store.send = send
        store.cutoff = store.ensure_cutoff(now, since)
        return store

    def close(self) -> None:
        if self._conn is None:
            return
        self._conn.close()
        self._conn = None

    def _migrate(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                repo TEXT NOT NULL,
                run_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('seen', 'triaged', 'notified', 'failed', 'skipped')),
                conclusion TEXT NOT NULL DEFAULT '',
                label TEXT NOT NULL DEFAULT '',
                decided_by TEXT NOT NULL DEFAULT '',
                slack_ts TEXT NOT NULL DEFAULT '',
                github_created_at TEXT NOT NULL DEFAULT '',
                github_updated_at TEXT NOT NULL DEFAULT '',
                first_seen_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                notified_at TEXT NOT NULL DEFAULT '',
                retry_count INTEGER NOT NULL DEFAULT 0,
                last_error TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (repo, run_id, attempt)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS counters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                at TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS lease (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                pid INTEGER NOT NULL,
                expires_at TEXT NOT NULL
            )
            """
        )

    def _meta_get(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        return str(row[0])

    def _meta_set(self, key: str, value: str) -> None:
        self._conn.execute(
            """
            INSERT INTO meta (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value
            """,
            (key, value),
        )

    def ensure_cutoff(self, now: datetime, since: datetime | None) -> datetime:
        """First launch stores now. A later launch keeps it unless --since replaces it."""
        if since is not None:
            chosen = as_utc(since)
            self._meta_set("cutoff", iso(chosen))
            return chosen
        current = self._meta_get("cutoff")
        if current:
            return parse_iso(current)
        chosen = as_utc(now)
        self._meta_set("cutoff", iso(chosen))
        return chosen

    def acquire(self, now: datetime, ttl_seconds: float, pid: int) -> bool:
        """Take the single-instance lease. An expired lease can be replaced."""
        expires = iso(as_utc(now) + timedelta(seconds=ttl_seconds))
        current = iso(as_utc(now))
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute("SELECT pid, expires_at FROM lease WHERE id=1").fetchone()
            if row is not None and int(row[0]) != pid and str(row[1]) > current:
                self._conn.execute("ROLLBACK")
                return False
            self._conn.execute(
                """
                INSERT INTO lease (id, pid, expires_at) VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET pid=excluded.pid, expires_at=excluded.expires_at
                """,
                (pid, expires),
            )
            self._conn.execute("COMMIT")
            return True
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def renew(self, now: datetime, ttl_seconds: float, pid: int) -> bool:
        expires = iso(as_utc(now) + timedelta(seconds=ttl_seconds))
        cursor = self._conn.execute(
            "UPDATE lease SET expires_at=? WHERE id=1 AND pid=?",
            (expires, pid),
        )
        return cursor.rowcount == 1

    def release(self, pid: int) -> None:
        self._conn.execute("DELETE FROM lease WHERE id=1 AND pid=?", (pid,))

    def get(self, repo: str, run_id: str, attempt: int) -> RunRow | None:
        row = self._conn.execute(
            """
            SELECT repo, run_id, attempt, status, conclusion, label, decided_by, slack_ts,
                   github_created_at, github_updated_at, first_seen_at, updated_at,
                   notified_at, retry_count, last_error
            FROM runs
            WHERE repo=? AND run_id=? AND attempt=?
            """,
            (repo, run_id, attempt),
        ).fetchone()
        if row is None:
            return None
        return RunRow(
            repo=str(row[0]),
            run_id=str(row[1]),
            attempt=int(row[2]),
            status=str(row[3]),
            conclusion=str(row[4]),
            label=str(row[5]),
            decided_by=str(row[6]),
            slack_ts=str(row[7]),
            github_created_at=str(row[8]),
            github_updated_at=str(row[9]),
            first_seen_at=str(row[10]),
            updated_at=str(row[11]),
            notified_at=str(row[12]),
            retry_count=int(row[13]),
            last_error=str(row[14]),
        )

    def save(
        self,
        *,
        repo: str,
        run_id: str,
        attempt: int,
        status: str,
        conclusion: str,
        github_created_at: str,
        github_updated_at: str,
        now: datetime,
        label: str = "",
        decided_by: str = "",
        retry_count: int = 0,
        last_error: str = "",
        notified_at: str = "",
        slack_ts: str = "",
    ) -> None:
        if status not in STATUSES:
            raise ValueError("unknown run status")
        stamp = iso(as_utc(now))
        self._conn.execute(
            """
            INSERT INTO runs (
                repo, run_id, attempt, status, conclusion, label, decided_by, slack_ts,
                github_created_at, github_updated_at, first_seen_at, updated_at,
                notified_at, retry_count, last_error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(repo, run_id, attempt) DO UPDATE SET
                status=excluded.status,
                conclusion=excluded.conclusion,
                label=excluded.label,
                decided_by=excluded.decided_by,
                slack_ts=excluded.slack_ts,
                github_created_at=excluded.github_created_at,
                github_updated_at=excluded.github_updated_at,
                updated_at=excluded.updated_at,
                notified_at=excluded.notified_at,
                retry_count=excluded.retry_count,
                last_error=excluded.last_error
            """,
            (
                repo,
                run_id,
                attempt,
                status,
                conclusion,
                label,
                decided_by,
                slack_ts,
                github_created_at,
                github_updated_at,
                stamp,
                stamp,
                notified_at,
                retry_count,
                last_error,
            ),
        )

    def earlier_notified(self, repo: str, run_id: str, attempt: int) -> bool:
        row = self._conn.execute(
            """
            SELECT 1 FROM runs
            WHERE repo=? AND run_id=? AND attempt<? AND status='notified'
            LIMIT 1
            """,
            (repo, run_id, attempt),
        ).fetchone()
        return row is not None

    def supersede_seen(self, repo: str, run_id: str, attempt: int, now: datetime) -> list[int]:
        """Close earlier open attempts so a grace timer cannot fire after a newer one exists."""
        rows = self._conn.execute(
            """
            SELECT attempt FROM runs
            WHERE repo=? AND run_id=? AND attempt<? AND status='seen'
            ORDER BY attempt
            """,
            (repo, run_id, attempt),
        ).fetchall()
        found = [int(row[0]) for row in rows]
        if not found:
            return []
        self._conn.execute(
            """
            UPDATE runs
            SET status='skipped', last_error=?, updated_at=?
            WHERE repo=? AND run_id=? AND attempt<? AND status='seen'
            """,
            ("superseded by attempt " + str(attempt), iso(as_utc(now)), repo, run_id, attempt),
        )
        return found

    def count_recent(self, kind: str, now: datetime, window_seconds: int = 3600) -> int:
        start = iso(as_utc(now) - timedelta(seconds=window_seconds))
        row = self._conn.execute(
            "SELECT COUNT(*) FROM counters WHERE kind=? AND at>=?",
            (kind, start),
        ).fetchone()
        return int(row[0])

    def record(self, kind: str, now: datetime) -> None:
        moment = as_utc(now)
        horizon = iso(moment - timedelta(hours=2))
        self._conn.execute("DELETE FROM counters WHERE at<?", (horizon,))
        self._conn.execute(
            "INSERT INTO counters (kind, at) VALUES (?, ?)",
            (kind, iso(moment)),
        )
