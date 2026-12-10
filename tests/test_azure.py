"""Azure adapter and watcher key tests. No network."""

import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage.events import AttemptInfo, FailureEvent
from triage.graph import apply_history, finalize, report
from triage.notify.message import build_message, render_slack_message, select_key_lines
from triage.sources.azure_pipelines import (
    MAX_LOG_BYTES,
    AzurePipelinesSource,
    _MISSING_MARKER,
    _trim_bytes,
    builds_to_runs,
    list_completed_builds,
    parse_azure_run,
    parse_azure_time,
)
from triage_main import reject_for_source
from watch import Outcome, process_poll
from watcher.poller import ObservedRun
from watcher.state import Store

T0 = datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)


def _build(branch="refs/pull/1/merge", name="SDK Validation", sha="b049b39042cc"):
    return {
        "id": 7166297,
        "status": "completed",
        "result": "failed",
        "sourceBranch": branch,
        "sourceVersion": sha,
        "definition": {"name": name},
        "_links": {"web": {"href": "https://dev.azure.com/azure-sdk/public/_build/results?buildId=7166297"}},
    }


def _timeline(issue_message, warning="WARNING-SENTINEL", job_name="Job", task_name="Generate SDK", with_issues=True):
    task = {
        "id": "task-1",
        "parentId": "job-1",
        "type": "Task",
        "name": task_name,
        "result": "failed",
        "attempt": 1,
        "log": {"id": 15},
    }
    if with_issues:
        task["issues"] = [
            {"type": "warning", "category": "General", "message": warning},
            {"type": "error", "category": "General", "message": issue_message},
        ]
    return {
        "records": [
            {
                "id": "job-1",
                "parentId": "phase-1",
                "type": "Job",
                "name": job_name,
                "result": "failed",
                "attempt": 1,
                "log": {"id": 27},
            },
            task,
        ]
    }


def _logs(line_count):
    return {"value": [{"id": 15, "lineCount": line_count, "type": "Container"}, {"id": 27, "lineCount": 20, "type": "Container"}]}


class Fake:
    def __init__(self):
        self.calls = []

    async def triage(self, owner, name, run_id):
        self.calls.append((owner, name, run_id))
        return Outcome(ok=True, label="infra", decided_by="d3", delivered=True, detail="dry")

    async def deliver(self, text, send):
        return text


class AzureTests(unittest.TestCase):
    def _run(self, coro):
        import asyncio

        asyncio.run(coro())

    def test_parse_and_cross_source_rejection(self):
        self.assertEqual(parse_azure_run("azure-sdk/public/7166297"), ("azure-sdk", "public", 7166297))
        url = "https://dev.azure.com/azure-sdk/public/_build/results?view=logs&buildId=7166297"
        self.assertEqual(parse_azure_run(url), ("azure-sdk", "public", 7166297))
        with self.assertRaises(SystemExit):
            parse_azure_run("https://github.com/acme/app/actions/runs/5")
        with self.assertRaises(SystemExit):
            reject_for_source("github", "https://dev.azure.com/azure-sdk/public/_build/results?buildId=1")
        with self.assertRaises(SystemExit):
            reject_for_source("azure", "https://github.com/acme/app/actions/runs/5")
        stamped = parse_azure_time("2026-12-10T07:45:48.1234567Z")
        self.assertEqual(stamped, datetime(2026, 12, 10, 7, 45, 48, 123456, tzinfo=timezone.utc))

    def test_trim_keeps_the_tail_and_the_cap_is_two_megabytes(self):
        self.assertEqual(MAX_LOG_BYTES, 2 * 1024 * 1024)
        raw, trimmed = _trim_bytes(b"abcdefghij", 4)
        self.assertTrue(trimmed)
        self.assertEqual(raw, b"ghij")

    def test_field_mapping_issues_and_neutralization(self):
        seen = []
        branch = "refs/heads/feat @channel"
        workflow = "*bad* <https://evil.example/x|click>"
        job_name = "Job @here"
        task_name = "Task <@U12345678>"
        issue = "Errors occurred @channel https://evil.example/secret while the build failed"

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            self.assertIsNone(request.headers.get("authorization"))
            self.assertEqual(request.headers.get("x-tfs-fedauthredirect"), "Suppress")
            path = request.url.path
            if path.endswith("/timeline"):
                return httpx.Response(200, json=_timeline(issue, job_name=job_name, task_name=task_name))
            if path.endswith("/logs"):
                return httpx.Response(200, json=_logs(12))
            if path.endswith("/logs/15"):
                self.assertEqual(request.headers.get("accept"), "text/plain")
                self.assertNotIn("startLine", str(request.url))
                return httpx.Response(200, text="2026-12-10T00:00:00Z ##[error] boom failed\n")
            if path.endswith("/7166297"):
                return httpx.Response(200, json=_build(branch, workflow))
            return httpx.Response(404)

        async def body():
            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as client:
                event = await AzurePipelinesSource(client).fetch("azure-sdk/public/7166297")
            self.assertEqual(event.source, "azure_pipelines")
            self.assertEqual(event.repo, "azure-sdk/public")
            self.assertEqual(event.run_id, "7166297")
            self.assertEqual(event.run_url, "https://dev.azure.com/azure-sdk/public/_build/results?buildId=7166297")
            self.assertEqual(event.ref, branch)
            self.assertEqual(event.sha, "b049b39042cc")
            self.assertEqual(event.workflow, workflow)
            self.assertEqual(event.attempts.attempts, [1])
            self.assertFalse(event.attempts.passed_on_retry)
            self.assertFalse(event.attempts.history_complete)
            self.assertIn("was not checked", event.attempts.note)
            self.assertNotIn("startLine", " ".join(str(item.url) for item in seen))
            key = job_name + " / " + task_name
            self.assertIn(key, event.job_logs)
            log = event.job_logs[key]
            self.assertTrue(log.startswith("[timeline errors]\n"))
            self.assertIn("##[error] boom failed", log)
            self.assertNotIn("WARNING-SENTINEL", log)
            self.assertNotIn("https://evil.example/secret", log)
            self.assertNotIn("@channel", log.split("[timeline errors]", 1)[-1].split("##[error]", 1)[0])
            self.assertIn("[mention]", log)
            self.assertIn("[link]", log)
            message = build_message(
                final_label="real_bug",
                decided_by="d3",
                d3_label="real_bug",
                d3_confidence=0.91,
                model_label="",
                disagreement=False,
                run_url=event.run_url,
                passed_on_retry=event.attempts.passed_on_retry,
                repo=event.repo,
                workflow=event.workflow,
                ref=event.ref,
                sha=event.sha,
                run_id=event.run_id,
                attempts=list(event.attempts.attempts),
                job_logs=event.job_logs,
                model_suggestion="",
            )
            rendered = render_slack_message(message)
            self.assertIn("attempt 1 failed", rendered)
            self.assertNotIn("passed on retry", rendered.lower())
            self.assertNotIn("retries were checked", rendered.lower())
            self.assertNotIn("@channel", rendered)
            self.assertNotIn("@here", rendered)
            self.assertNotIn("<@U", rendered)
            self.assertNotIn("https://evil", rendered)
            self.assertNotIn("*bad*", rendered)
            text = report(
                {
                    "event": event,
                    "run_ref": "azure-sdk/public/7166297",
                    "final_label": "real_bug",
                    "decided_by": "d3",
                    "reason": "Base. passed_on_retry is false, so history leaves the base label unchanged.",
                    "d3_label": "real_bug",
                    "confidence": 0.91,
                }
            )["report"]
            self.assertIn("history_complete=false", text)
            self.assertIn("was not checked", text)

        self._run(body)

    def test_long_log_uses_one_tail_range(self):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/timeline"):
                return httpx.Response(200, json=_timeline("Errors occurred in the task", with_issues=True))
            if path.endswith("/logs"):
                return httpx.Response(200, json=_logs(6000))
            if path.endswith("/logs/15"):
                self.assertIn("startLine=4001", str(request.url))
                self.assertIn("endLine=6000", str(request.url))
                self.assertEqual(request.headers.get("accept"), "text/plain")
                return httpx.Response(200, text="tail line\n")
            if path.endswith("/7166297"):
                return httpx.Response(200, json=_build())
            return httpx.Response(404)

        async def body():
            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as client:
                event = await AzurePipelinesSource(client).fetch("azure-sdk/public/7166297")
            self.assertIn("Kept lines 4001-6000 of 6000", event.fetch_note)
            self.assertNotIn(_MISSING_MARKER, event.fetch_note)
            log = next(iter(event.job_logs.values()))
            self.assertIn("[timeline errors]", log)
            self.assertIn("tail line", log)

        self._run(body)

    def test_empty_task_log_falls_back_to_the_job_log(self):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/timeline"):
                return httpx.Response(200, json=_timeline("Errors occurred", with_issues=False))
            if path.endswith("/logs"):
                return httpx.Response(200, json=_logs(8))
            if path.endswith("/logs/15"):
                return httpx.Response(200, text="")
            if path.endswith("/logs/27"):
                return httpx.Response(200, text="##[error] from the job log\n")
            if path.endswith("/7166297"):
                return httpx.Response(200, json=_build())
            return httpx.Response(404)

        async def body():
            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as client:
                event = await AzurePipelinesSource(client).fetch("azure-sdk/public/7166297")
            log = next(iter(event.job_logs.values()))
            self.assertIn("##[error] from the job log", log)
            self.assertIn("empty body", event.fetch_note)
            self.assertIn("job log was used", event.fetch_note)
            self.assertNotIn(_MISSING_MARKER, event.fetch_note)

        self._run(body)

    def test_slice_without_marker_or_issue_is_noted(self):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/timeline"):
                payload = _timeline("", with_issues=False)
                return httpx.Response(200, json=payload)
            if path.endswith("/logs"):
                return httpx.Response(200, json=_logs(4))
            if path.endswith("/logs/15"):
                return httpx.Response(200, text="Finishing: Generate SDK\n")
            if path.endswith("/7166297"):
                return httpx.Response(200, json=_build())
            return httpx.Response(404)

        async def body():
            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as client:
                event = await AzurePipelinesSource(client).fetch("azure-sdk/public/7166297")
            self.assertIn(_MISSING_MARKER, event.fetch_note)
            text = report({"event": event, "run_ref": "azure-sdk/public/7166297"})["report"]
            self.assertIn("no ##[error] line", text)
            self.assertIn("history_complete=false", text)

        self._run(body)

    def test_retry_after_a_503(self):
        calls = {"build": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/7166297") and not path.endswith("/timeline") and "/logs" not in path:
                calls["build"] += 1
                if calls["build"] == 1:
                    return httpx.Response(503, text="busy")
                return httpx.Response(200, json=_build())
            if path.endswith("/timeline"):
                return httpx.Response(200, json=_timeline("Errors occurred"))
            if path.endswith("/logs"):
                return httpx.Response(200, json=_logs(3))
            if path.endswith("/logs/15"):
                return httpx.Response(200, text="##[error] boom\n")
            return httpx.Response(404)

        async def body():
            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as client:
                event = await AzurePipelinesSource(client).fetch("azure-sdk/public/7166297")
            self.assertEqual(calls["build"], 2)
            self.assertEqual(event.run_id, "7166297")

        self._run(body)

    def test_graph_reason_stays_and_slack_does_not_claim_a_retry_check(self):
        label, decided_by, reason = apply_history("real_bug", "d3", "Base.", False, True)
        self.assertEqual(label, "real_bug")
        self.assertEqual(decided_by, "d3")
        self.assertIn("passed_on_retry is false, so history leaves the base label unchanged.", reason)
        message = build_message(
            final_label="real_bug",
            decided_by="d3",
            d3_label="real_bug",
            d3_confidence=0.95,
            model_label="",
            disagreement=False,
            run_url="https://dev.azure.com/azure-sdk/public/_build/results?buildId=1",
            passed_on_retry=False,
            repo="azure-sdk/public",
            workflow="SDK Validation",
            ref="refs/pull/1/merge",
            sha="b049b39042cc",
            run_id="1",
            attempts=[1],
            job_logs={"Job / Generate SDK": "##[error] boom\n"},
            model_suggestion="",
        )
        rendered = render_slack_message(message)
        self.assertIn("attempt 1 failed", rendered)
        self.assertNotIn("passed on retry", rendered.lower())
        self.assertNotIn("retries were checked", rendered.lower())
        self.assertNotIn("history leaves", rendered.lower())

    def test_key_lines_rank_timeline_then_error_marker_and_drop_zero_counts(self):
        job = "Job / Generate SDK @channel"
        logs = {
            job: "\n".join([
                "[timeline errors]",
                "Errors occurred while generating SDK from specification/sql. @here https://evil.example/secret",
                "2026-12-10T07:43:01.0000000Z ##[error]tsp-client rejected output-dir",
                "2026-12-10T07:44:40.6573327Z 07:44:40.656 info [.Net] 0 Error(s)",
                "2026-12-10T07:44:51.0000000Z [.Net] 0 errors",
                "2026-12-10T07:45:00.0000000Z no errors",
                "2026-12-10T07:45:10.0000000Z 0 failed",
                "2026-12-10T07:45:20.0000000Z compiler error: missing type Foo",
                "2026-12-10T07:45:30.0000000Z Process completed with exit code 1",
            ])
        }
        chosen = select_key_lines(logs)
        self.assertEqual(len(chosen), 3)
        self.assertIn("specification/sql", chosen[0])
        self.assertIn("tsp-client rejected output-dir", chosen[1])
        self.assertIn("missing type Foo", chosen[2])
        self.assertNotIn("@channel", chosen[0])
        self.assertIn("[mention]", chosen[0])
        joined = "\n".join(chosen)
        self.assertNotIn("0 Error(s)", joined)
        self.assertNotIn("0 errors", joined)
        self.assertNotIn("no errors", joined)
        self.assertNotIn("0 failed", joined)
        self.assertEqual(select_key_lines({"job": "2026-12-10T07:44:40.657Z [.Net] 0 Error(s)\n"}), [])
        mixed = select_key_lines({"job": "step 0 Error(s) then FAILED tests/test_calc.py::test_total"})
        self.assertEqual(len(mixed), 1)
        self.assertIn("FAILED tests/test_calc.py::test_total", mixed[0])

        message = build_message(
            final_label="real_bug",
            decided_by="d3",
            d3_label="real_bug",
            d3_confidence=0.91,
            model_label="",
            disagreement=False,
            run_url="https://dev.azure.com/azure-sdk/public/_build/results?buildId=1",
            passed_on_retry=False,
            repo="azure-sdk/public",
            workflow="SDK Validation",
            ref="refs/pull/1/merge",
            sha="b049b39042cc",
            run_id="1",
            attempts=[1],
            job_logs=logs,
            model_suggestion="",
        )
        rendered = render_slack_message(message)
        self.assertLess(rendered.index("specification/sql"), rendered.index("tsp-client rejected output-dir"))
        self.assertLess(rendered.index("tsp-client rejected output-dir"), rendered.index("missing type Foo"))
        self.assertNotIn("0 Error(s)", rendered)
        self.assertNotIn("@channel", rendered)
        self.assertNotIn("@here", rendered)
        self.assertNotIn("https://evil", rendered)
        self.assertIn("[mention]", rendered)
        self.assertIn("[link]", rendered)

    def test_finalize_reason_when_history_is_incomplete(self):
        result = finalize(self._verdict(history_complete=False, passed_on_retry=False))
        self.assertEqual(result["final_label"], "real_bug")
        self.assertEqual(result["decided_by"], "d3")
        self.assertIn(
            "Retry history is not available for this source, so no history rule was applied.",
            result["reason"],
        )
        self.assertNotIn("passed_on_retry is false", result["reason"])
        self.assertNotIn("history leaves the base label", result["reason"])
        print("INCOMPLETE HISTORY REASON:\n" + result["reason"])

    def test_finalize_reason_when_history_is_complete(self):
        result = finalize(self._verdict(history_complete=True, passed_on_retry=False))
        self.assertEqual(result["final_label"], "real_bug")
        self.assertEqual(result["decided_by"], "d3")
        self.assertIn(
            "passed_on_retry is false, so history leaves the base label unchanged.",
            result["reason"],
        )
        self.assertNotIn("Retry history is not available", result["reason"])
        print("COMPLETE HISTORY REASON:\n" + result["reason"])

        passed = finalize(self._verdict(history_complete=True, passed_on_retry=True))
        self.assertEqual(passed["final_label"], "flaky")
        self.assertEqual(passed["decided_by"], "history rule")
        self.assertIn("History rule: same commit passed on retry, so the final label is flaky.", passed["reason"])
        self.assertNotIn("Retry history is not available", passed["reason"])

    def _verdict(self, *, history_complete: bool, passed_on_retry: bool) -> dict:
        return {
            "event": FailureEvent(
                source="github_actions" if history_complete else "azure_pipelines",
                repo="acme/app",
                run_id="1",
                run_url="https://example.test/1",
                ref="refs/heads/main",
                sha="abc123",
                workflow="ci",
                job_logs={},
                attempts=AttemptInfo(
                    [1, 2] if passed_on_retry else [1],
                    passed_on_retry,
                    history_complete,
                    "checked" if history_complete else "not checked",
                ),
            ),
            "d3_label": "real_bug",
            "confidence": 0.99,
            "llm_verdict": {},
        }

    def test_sqlite_keys_do_not_collide_and_only_failed_builds_are_triaged(self):
        payload = {
            "value": [
                {"id": 11, "status": "completed", "result": "failed", "finishTime": "2026-12-10T07:45:48Z"},
                {"id": 12, "status": "completed", "result": "succeeded", "finishTime": "2026-12-10T07:40:00Z"},
                {"id": 13, "status": "completed", "result": "canceled", "finishTime": "2026-12-10T07:30:00Z"},
                {"id": 14, "status": "completed", "result": "partiallySucceeded", "finishTime": "2026-12-10T07:20:00Z"},
                {"id": 15, "status": "completed", "result": "failed", "finishTime": "2026-12-09T07:00:00Z"},
            ]
        }
        runs = builds_to_runs(payload, "azure-sdk", "public")
        self.assertEqual([run.run_id for run in runs], ["11", "12", "13", "14", "15"])
        self.assertEqual([run.conclusion for run in runs], ["failure", "success", "canceled", "partiallySucceeded", "failure"])
        self.assertTrue(all(run.slug == "azure:azure-sdk/public" for run in runs))
        self.assertTrue(all(run.attempt == 1 for run in runs))
        in_window = [run for run in runs if run.created_at >= T0 - timedelta(hours=2)]
        github = ObservedRun(
            owner="azure-sdk",
            name="public",
            run_id="11",
            attempt=1,
            status="completed",
            conclusion="failure",
            created_at=T0,
            updated_at=T0,
        )

        async def body():
            fake = Fake()
            with tempfile.TemporaryDirectory() as folder:
                store = Store.open(Path(folder), send=False, now=T0, since=T0 - timedelta(hours=2))
                try:
                    await process_poll(
                        store,
                        in_window + [github],
                        fake.triage,
                        fake.deliver,
                        now=T0,
                        grace=0,
                        send=False,
                        emit=lambda _line: None,
                    )
                    azure_row = store.get("azure:azure-sdk/public", "11", 1)
                    github_row = store.get("azure-sdk/public", "11", 1)
                    self.assertIsNotNone(azure_row)
                    self.assertIsNotNone(github_row)
                    self.assertEqual(azure_row.status, "notified")
                    self.assertEqual(github_row.status, "notified")
                    self.assertEqual(store.get("azure:azure-sdk/public", "12", 1).status, "skipped")
                    self.assertEqual(store.get("azure:azure-sdk/public", "13", 1).status, "skipped")
                    self.assertEqual(store.get("azure:azure-sdk/public", "14", 1).status, "skipped")
                    self.assertIsNone(store.get("powershell/PowerShell", "201013", 1))
                    self.assertEqual(
                        fake.calls,
                        [("azure-sdk", "public", "11"), ("azure-sdk", "public", "11")],
                    )
                finally:
                    store.close()

        self._run(body)

    def test_list_filter_is_completed_and_anonymous(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertIsNone(request.headers.get("authorization"))
            text = str(request.url)
            self.assertIn("statusFilter=completed", text)
            self.assertIn("api-version=7.1", text)
            self.assertNotIn("resultFilter", text)
            self.assertNotIn("%2524", text)
            return httpx.Response(
                200,
                json={
                    "value": [
                        {"id": 21, "status": "completed", "result": "failed", "finishTime": "2026-12-10T07:50:00Z"},
                        {"id": 22, "status": "completed", "result": "succeeded", "finishTime": "2026-12-09T01:00:00Z"},
                    ]
                },
            )

        async def body():
            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as client:
                runs, older = await list_completed_builds(client, "azure-sdk", "public", T0 - timedelta(hours=1))
            self.assertEqual(older, 1)
            self.assertEqual([run.run_id for run in runs], ["21"])
            self.assertEqual(runs[0].slug, "azure:azure-sdk/public")
            self.assertEqual(runs[0].conclusion, "failure")

        self._run(body)


if __name__ == "__main__":
    unittest.main()
