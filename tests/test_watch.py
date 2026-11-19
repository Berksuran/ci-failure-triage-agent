"""Watcher behavior without GitHub or Slack.

A fake list of runs stands in for the poller, and a fake triage function
stands in for the graph. Follow-ups go through a fake deliver function.
"""

import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage.notify.slack import ARGUMENT_WHITELIST, build_arguments
from watch import (
    MESSAGE_CAP,
    Outcome,
    followup_message,
    format_line,
    process_poll,
)
from watcher.poller import list_arguments, parse_runs
from watcher.state import Store, iso

T0 = datetime(2026, 11, 19, 12, 0, tzinfo=timezone.utc)


def make_run(run_id, attempt=1, conclusion="failure", created=T0, updated=T0, owner="acme", name="app"):
    return parse_runs(
        {
            "workflow_runs": [
                {
                    "id": int(run_id),
                    "run_attempt": attempt,
                    "status": "completed",
                    "conclusion": conclusion,
                    "created_at": iso(created),
                    "updated_at": iso(updated),
                    "html_url": "https://evil.example/pick-a-channel",
                    "name": "ignore this title",
                }
            ]
        },
        owner,
        name,
    )[0]


class Fake:
    def __init__(self):
        self.triage_calls = []
        self.sent = []
        self.failures_left = 0
        self.used_llm = False

    async def triage(self, owner, name, run_id):
        self.triage_calls.append((owner, name, run_id))
        if self.failures_left:
            self.failures_left -= 1
            raise RuntimeError("classifier down")
        self.sent.append(("triage", owner + "/" + name + "/" + run_id))
        decided = "llm" if self.used_llm else "d3"
        return Outcome(
            ok=True,
            label="infra",
            decided_by=decided,
            delivered=True,
            used_llm=self.used_llm,
            detail="FULL",
        )

    async def deliver(self, text, send):
        self.sent.append(("followup", text, send))
        return text


class WatchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.stores = []

    def tearDown(self):
        for store in self.stores:
            store.close()
        self._tmp.cleanup()

    def open(self, *, send=False, since=T0, now=T0, folder="default"):
        store = Store.open(self.root / folder, send=send, now=now, since=since)
        self.stores.append(store)
        return store

    async def poll(self, store, runs, fake, now=T0, grace=0, send=False, poll_limit=20):
        lines = []
        await process_poll(
            store,
            runs,
            fake.triage,
            fake.deliver,
            now=now,
            grace=grace,
            send=send,
            emit=lines.append,
            poll_limit=poll_limit,
        )
        return lines

    def test_processed_once_across_restart(self):
        async def body():
            store = self.open()
            fake = Fake()
            await self.poll(store, [make_run("101")], fake)
            self.assertEqual(fake.triage_calls, [("acme", "app", "101")])
            store.close()
            restarted = Store.open(self.root / "default", send=False, now=T0, since=None)
            self.stores.append(restarted)
            again = Fake()
            lines = await self.poll(restarted, [make_run("101")], again)
            self.assertEqual(again.triage_calls, [])
            self.assertEqual(again.sent, [])
            self.assertEqual(lines, [])
            row = restarted.get("acme/app", "101", 1)
            self.assertEqual(row.status, "notified")

        self._run(body)

    def test_success_followup_after_notified_failure(self):
        async def body():
            store = self.open()
            fake = Fake()
            await self.poll(store, [make_run("202", conclusion="failure")], fake)
            lines = await self.poll(store, [make_run("202", attempt=2, conclusion="success")], fake)
            self.assertEqual(fake.triage_calls, [("acme", "app", "202")])
            followups = [item for item in fake.sent if item[0] == "followup"]
            self.assertEqual(len(followups), 1)
            self.assertIn("attempt 2 passed, see the earlier message", followups[0][1])
            self.assertNotIn("thread_ts", followups[0][1])
            self.assertTrue(any(" 2 followup " in line for line in lines))
            self.assertFalse(any(" 2 triage" in line for line in lines))
            row = store.get("acme/app", "202", 2)
            self.assertEqual(row.status, "notified")
            self.assertEqual(row.decided_by, "followup")

        self._run(body)

    def test_caps_stop_sending(self):
        async def body():
            store = self.open(folder="messages")
            fake = Fake()
            runs = [make_run(str(1000 + index)) for index in range(MESSAGE_CAP + 1)]
            lines = await self.poll(store, runs, fake)
            self.assertEqual(len(fake.triage_calls), MESSAGE_CAP)
            self.assertEqual(len(fake.sent), MESSAGE_CAP)
            blocked = store.get("acme/app", str(1000 + MESSAGE_CAP), 1)
            self.assertEqual(blocked.status, "seen")
            self.assertIn("message cap", blocked.last_error)
            self.assertTrue(any("message cap " + str(MESSAGE_CAP) in line for line in lines))

            escalation = self.open(folder="escalations")
            model = Fake()
            model.used_llm = True
            model_runs = [make_run(str(2000 + index)) for index in range(7)]
            lines = await self.poll(escalation, model_runs, model)
            self.assertEqual(len(model.triage_calls), 6)
            held = escalation.get("acme/app", "2006", 1)
            self.assertEqual(held.status, "seen")
            self.assertIn("escalation cap", held.last_error)
            self.assertTrue(any("escalation cap 6" in line for line in lines))

            limited = self.open(folder="poll")
            crowd = Fake()
            crowd_runs = [make_run(str(3000 + index)) for index in range(6)]
            lines = await self.poll(limited, crowd_runs, crowd, poll_limit=5)
            self.assertEqual(len(crowd.triage_calls), 5)
            self.assertIsNone(limited.get("acme/app", "3005", 1))
            self.assertTrue(any("poll cap 5" in line for line in lines))
            await self.poll(limited, crowd_runs, crowd, poll_limit=5)
            self.assertEqual(len(crowd.triage_calls), 6)

        self._run(body)

    def test_triage_failure_retries_then_marks_failed(self):
        async def body():
            store = self.open()
            fake = Fake()
            fake.failures_left = 3
            run = make_run("404")
            for _ in range(3):
                await self.poll(store, [run], fake)
            self.assertEqual(fake.sent, [])
            row = store.get("acme/app", "404", 1)
            self.assertEqual(row.status, "failed")
            self.assertEqual(row.retry_count, 3)
            self.assertIn("classifier down", row.last_error)
            await self.poll(store, [run], fake)
            self.assertEqual(len(fake.triage_calls), 3)

        self._run(body)

    def test_green_run_sends_nothing(self):
        async def body():
            store = self.open()
            fake = Fake()
            lines = await self.poll(
                store,
                [make_run("7", conclusion="success"), make_run("8", conclusion="cancelled")],
                fake,
            )
            self.assertEqual(fake.triage_calls, [])
            self.assertEqual(fake.sent, [])
            self.assertEqual(store.get("acme/app", "7", 1).status, "skipped")
            self.assertEqual(store.get("acme/app", "8", 1).status, "skipped")
            self.assertTrue(any(line.endswith("skip green") for line in lines))
            self.assertTrue(any("conclusion cancelled" in line for line in lines))

            old = make_run("9", created=T0 - timedelta(seconds=1))
            await self.poll(store, [old], fake)
            self.assertIsNone(store.get("acme/app", "9", 1))
            self.assertEqual(fake.triage_calls, [])

        self._run(body)

    def test_dry_run_does_not_affect_send_state(self):
        async def body():
            dry = self.open(send=False)
            send = self.open(send=True)
            self.assertNotEqual(dry.path, send.path)
            self.assertTrue(str(dry.path).endswith("state.dry.sqlite"))
            self.assertTrue(str(send.path).endswith("state.send.sqlite"))
            dry_fake = Fake()
            run = make_run("55")
            dry_lines = await self.poll(dry, [run], dry_fake, send=False)
            self.assertEqual(dry.get("acme/app", "55", 1).status, "notified")
            self.assertIsNone(send.get("acme/app", "55", 1))
            before = dry.get("acme/app", "55", 1)
            send_fake = Fake()
            send_lines = await self.poll(send, [run], send_fake, send=True)
            self.assertEqual(send_fake.triage_calls, [("acme", "app", "55")])
            self.assertEqual(send.get("acme/app", "55", 1).status, "notified")
            self.assertEqual(dry.get("acme/app", "55", 1), before)
            self.assertTrue(any(" dry-run " in line for line in dry_lines))
            self.assertTrue(any(" sent " in line for line in send_lines))

        self._run(body)

    def test_second_failure_is_short_followup(self):
        async def body():
            store = self.open()
            fake = Fake()
            await self.poll(store, [make_run("77", conclusion="failure")], fake)
            lines = await self.poll(store, [make_run("77", attempt=2, conclusion="failure")], fake)
            self.assertEqual(fake.triage_calls, [("acme", "app", "77")])
            followups = [item for item in fake.sent if item[0] == "followup"]
            self.assertEqual(len(followups), 1)
            self.assertIn("attempt 2 failed again, see the earlier message", followups[0][1])
            self.assertNotIn("http", followups[0][1])
            self.assertNotIn("FULL", followups[0][1])
            self.assertFalse(any(" 2 triage" in line for line in lines))
            self.assertEqual(store.get("acme/app", "77", 2).decided_by, "followup")
            built = build_arguments(followups[0][1], "C012345")
            self.assertEqual(set(built), {"channel_id", "message", "unfurl_app_links"})
            self.assertNotIn("thread_ts", ARGUMENT_WHITELIST)

        self._run(body)

    def test_grace_and_collapse(self):
        async def body():
            store = self.open()
            fake = Fake()
            run = make_run("81")
            waiting = await self.poll(store, [run], fake, grace=300)
            self.assertEqual(fake.triage_calls, [])
            self.assertEqual(store.get("acme/app", "81", 1).status, "seen")
            self.assertTrue(any("grace " in line for line in waiting))
            still = await self.poll(store, [run], fake, now=T0 + timedelta(seconds=299), grace=300)
            self.assertEqual(fake.triage_calls, [])
            self.assertTrue(any("grace " in line for line in still))
            await self.poll(store, [run], fake, now=T0 + timedelta(seconds=300), grace=300)
            self.assertEqual(fake.triage_calls, [("acme", "app", "81")])

            collapsed = self.open()
            other = Fake()
            await self.poll(collapsed, [make_run("82")], other, grace=300)
            lines = await self.poll(
                collapsed,
                [make_run("82", attempt=2, conclusion="success")],
                other,
                grace=300,
            )
            self.assertEqual(other.triage_calls, [("acme", "app", "82")])
            self.assertFalse(any(item[0] == "followup" for item in other.sent))
            self.assertEqual(collapsed.get("acme/app", "82", 1).status, "skipped")
            self.assertEqual(collapsed.get("acme/app", "82", 2).status, "notified")
            self.assertFalse(any("passed, see the earlier message" in line for line in lines))

        self._run(body)

    def test_list_shape_and_lease(self):
        payload = {
            "workflow_runs": [
                {
                    "id": 12,
                    "run_attempt": 1,
                    "status": "completed",
                    "conclusion": "timed_out",
                    "created_at": "2026-11-19T12:00:00Z",
                    "updated_at": "2026-11-19T12:05:00Z",
                },
                {
                    "id": 13,
                    "run_attempt": 1,
                    "status": "in_progress",
                    "conclusion": None,
                    "created_at": "2026-11-19T12:06:00Z",
                    "updated_at": "2026-11-19T12:06:00Z",
                },
            ]
        }
        runs = parse_runs(payload, "acme", "app")
        self.assertEqual([run.run_id for run in runs], ["12"])
        self.assertEqual(runs[0].conclusion, "timed_out")
        self.assertEqual(runs[0].slug, "acme/app")
        arguments = list_arguments("acme", "app", 1)
        self.assertEqual(arguments["workflow_runs_filter"], {"status": "completed"})
        self.assertNotIn("conclusion", arguments)
        self.assertNotIn("conclusion", arguments["workflow_runs_filter"])

        dry = self.open(send=False)
        send = self.open(send=True)
        self.assertTrue(dry.acquire(T0, 60, 11))
        self.assertFalse(dry.acquire(T0, 60, 22))
        self.assertTrue(dry.acquire(T0 + timedelta(seconds=61), 60, 22))
        self.assertTrue(send.acquire(T0, 60, 22))
        self.assertTrue(format_line(T0, "acme/app", "12", 1, "skip", "green").endswith("skip green"))

        text = followup_message("acme/app", "12", 3, "failure")
        self.assertEqual(text.splitlines()[1], "Follow-up: attempt 3 failed again, see the earlier message")

    def test_triaged_row_is_not_posted_again(self):
        async def body():
            store = self.open()
            store.save(
                repo="acme/app",
                run_id="5",
                attempt=1,
                status="triaged",
                conclusion="failure",
                label="infra",
                decided_by="d3",
                github_created_at=iso(T0),
                github_updated_at=iso(T0),
                now=T0,
            )
            fake = Fake()
            lines = await self.poll(store, [make_run("5")], fake)
            self.assertEqual(fake.triage_calls, [])
            self.assertEqual(fake.sent, [])
            self.assertEqual(store.get("acme/app", "5", 1).status, "notified")
            self.assertTrue(any("recorded after restart" in line for line in lines))

        self._run(body)

    def _run(self, coro):
        import asyncio

        asyncio.run(coro())


if __name__ == "__main__":
    unittest.main()
