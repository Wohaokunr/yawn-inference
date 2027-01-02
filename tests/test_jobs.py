import asyncio
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

import httpx2
from test_video import FILE, OUTPUT, REQUEST, P
from wire import ASTRA, message, response, wire

from yawn_inference import (
    BatchItem,
    Client,
    InferenceError,
    RemoteJob,
    SubmissionUnknown,
    WaitTimeout,
    background,
    submit_batch,
)


class RestartTests(unittest.TestCase):
    def test_resume_in_independent_processes(self):
        with tempfile.TemporaryDirectory() as folder:
            worker = [
                sys.executable,
                str(Path(__file__).with_name("job_worker.py")),
                folder,
            ]
            subprocess.run(worker, check=True, timeout=45)
            record = (Path(folder) / "job.json").read_text(encoding="utf-8")
            self.assertNotIn("sensitive input", record)
            self.assertNotIn("local", record)
            for _ in range(2):
                subprocess.run(worker, check=True, timeout=45)
            with closing(sqlite3.connect(Path(folder) / "receipts.db")) as db:
                self.assertEqual(
                    db.execute("SELECT * FROM effects").fetchall(), [("validated",)]
                )
                rows = db.execute("SELECT usage FROM yawn_receipts").fetchall()
                self.assertEqual(
                    [json.loads(usage) for (usage,) in rows], [{"total_tokens": 18}]
                )


class BackgroundTests(unittest.IsolatedAsyncioTestCase):
    async def test_video_restart_authorization_and_rollback(self):
        sent = []

        def peer(req):
            sent.append(req.url.path)
            if req.method == "POST":
                data = json.loads(req.content)
                self.assertEqual(
                    data["background_options"], {"completion_window": "2h"}
                )
                self.assertEqual(data["service_tier"], "default")
                self.assertTrue(data["background"])
                self.assertFalse(data["stream"] or data["store"])
                self.assertEqual(data["tools"][0]["type"], "video_read")
                self.assertEqual(data["input"][0]["content"][0]["file_id"], FILE.id)
                self.assertEqual(
                    req.headers["X-Client-Request-Id"],
                    data["metadata"]["yawn_reference"],
                )
                return httpx2.Response(
                    200,
                    json=response(
                        model=ASTRA.model, status="queued", metadata=data["metadata"]
                    ),
                )
            return httpx2.Response(
                200,
                json=response(
                    REQUEST,
                    OUTPUT,
                    message("frame"),
                    model=ASTRA.model,
                    metadata={"yawn_reference": job.reference},
                    usage={"total_tokens": 11},
                ),
            )

        with wire(peer):
            job = await background(P, "1.5?", video=FILE, window="2h")
            saved = job.dumps()
            with self.assertRaisesRegex(InferenceError, "wrong_owner"):
                RemoteJob.load(saved, owner="other", output_budget=4096)
            with self.assertRaisesRegex(InferenceError, "budget"):
                RemoteJob.load(saved, owner=P.owner, output_budget=2047)
            with self.assertRaisesRegex(InferenceError, "invalid_job"):
                RemoteJob.load(
                    saved.replace(job.id, "../foreign"),
                    owner=P.owner,
                    output_budget=2048,
                )
            job = RemoteJob.load(saved, owner=P.owner, output_budget=2048)
            revoked = replace(P, current=AsyncMock(return_value=False))
            with self.assertRaisesRegex(InferenceError, "revoked"):
                await job.poll(revoked)
            self.assertEqual(sent, ["/v1/responses"])
            job = await job.wait(P)
            self.assertTrue(job.result.parts[0].near(1.5, tolerance=0.05))
            with closing(sqlite3.connect(":memory:")) as db:
                db.execute("CREATE TABLE effects (value TEXT)")

                def save(db, item):
                    db.execute("INSERT INTO effects VALUES (?)", (item.result.text,))

                def reject(db, item):
                    save(db, item)
                    raise ValueError("rollback")

                with self.assertRaisesRegex(ValueError, "rollback"):
                    await job.consume(P, db, reject)
                with self.assertRaisesRegex(InferenceError, "revoked"):
                    await job.consume(revoked, db, save)
                with self.assertRaisesRegex(TypeError, "synchronous"):
                    await job.consume(P, db, AsyncMock())
                self.assertEqual(await job.consume(P, db, save), (job.id,))
                self.assertEqual(await job.consume(P, db, save), ())
                self.assertEqual(
                    db.execute("SELECT * FROM effects").fetchall(), [("frame",)]
                )
                self.assertEqual(
                    json.loads(
                        db.execute("SELECT usage FROM yawn_receipts").fetchone()[0]
                    )["total_tokens"],
                    11,
                )

    async def test_unknown_never_resubmits(self):
        references = []

        def peer(req):
            ref = req.headers["X-Client-Request-Id"]
            references.append(ref)
            if len(references) == 1:
                raise httpx2.ReadTimeout("sensitive input")
            return httpx2.Response(
                200,
                json=response(
                    model=ASTRA.model,
                    status="unexpected",
                    metadata={"yawn_reference": ref},
                ),
            )

        with wire(peer):
            async with Client(P, retries=3) as client:
                with self.assertRaises(SubmissionUnknown) as exc:
                    await background(client, "sensitive input")
                self.assertIsNone(exc.exception.job)
                self.assertEqual(references, [exc.exception.reference])
                with self.assertRaises(SubmissionUnknown) as exc:
                    await background(client, "sensitive input", reference="a" * 32)
                self.assertEqual(exc.exception.job.id, "resp_synthetic")
                self.assertEqual(exc.exception.reference, "a" * 32)
                self.assertEqual(client.usage, {"attempts": 2})

    async def test_wait_timed_out_cancel_and_failure(self):
        status = "queued"

        def peer(req):
            if req.url.path.endswith("/cancel"):
                self.assertEqual(req.method, "POST")
                stage = "cancelled"
            else:
                stage = status
            meta = (
                json.loads(req.content)["metadata"]
                if req.content
                else {"yawn_reference": job.reference}
            )
            return httpx2.Response(
                200, json=response(model=ASTRA.model, status=stage, metadata=meta)
            )

        before = set(asyncio.all_tasks())
        with wire(peer):
            job = await background(P, "hello")
            status = "in_progress"
            with self.assertRaises(WaitTimeout) as exc:
                await job.wait(P, timeout=0.05)
            self.assertEqual(exc.exception.job.status, status)
            self.assertFalse(exc.exception.job.terminal)
            self.assertEqual((await job.cancel(P)).status, "cancelled")
            status = "failed"
            failed = await job.poll(P)
            self.assertEqual(failed.error, "failed")
            self.assertEqual(failed.result.outcome, "incomplete")
            with self.assertRaisesRegex(InferenceError, "invalid_job_response"):
                await replace(job, reference="a" * 32).poll(P)
        self.assertFalse(asyncio.all_tasks() - before)


def result_line(key):
    body = response(
        message(key.upper()), tools=[], parallel_tool_calls=True, tool_choice="auto"
    )
    return {"custom_id": key, "response": {"status_code": 200, "body": body}}


class BatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.items = [BatchItem(k, "input " + k) for k in ["a", "b", "c", "d", "e"]]
        self.out = [result_line("c"), result_line("a")]
        self.err = [
            {"custom_id": "b", "error": {"code": "batch_expired"}},
            {
                "custom_id": "d",
                "response": {
                    "status_code": 400,
                    "body": {"error": {"code": "invalid"}},
                },
            },
        ]
        self.submissions = []
        self.uploads = []
        self.status = "expired"
        self.deleted = []

    def peer(self, req):
        path = req.url.path
        if path == "/v1/files":
            rows = [
                json.loads(line)
                for line in req.content.splitlines()
                if line.startswith(b"{")
            ]
            self.uploads.append(rows)
            return httpx2.Response(
                200,
                json={
                    "id": "file-batch",
                    "purpose": "batch",
                    "filename": "requests.jsonl",
                },
            )
        if path == "/v1/files/file-batch" and req.method == "DELETE":
            self.deleted.append(path)
            return httpx2.Response(200, json={"id": "file-batch", "deleted": True})
        if path.endswith("/content"):
            rows = self.out if path == "/v1/files/file-out/content" else self.err
            return httpx2.Response(
                200, content=b"".join(json.dumps(row).encode() + b"\n" for row in rows)
            )
        if path == "/v1/batches":
            self.submissions.append(json.loads(req.content))
            if self.status == "reject":
                return httpx2.Response(400, json={"error": {"message": "bad"}})
            status = "validating"
        elif path.endswith("/cancel"):
            status = "cancelling"
        else:
            status = self.status
        return httpx2.Response(
            200,
            json={
                "id": "batch_test",
                "status": status,
                "input_file_id": "file-batch",
                "endpoint": "/v1/responses",
                "metadata": self.submissions[-1]["metadata"],
                "output_file_id": "file-out",
                "error_file_id": "file-err",
            },
        )

    async def test_partial_expired_ordered_and_retry_only_confirmed(self):
        with wire(self.peer):
            async with Client(P) as client:
                job = await submit_batch(client, self.items)
                self.assertEqual(
                    [r["custom_id"] for r in self.uploads[0]], list("abcde")
                )
                self.assertFalse(self.uploads[0][0]["body"]["store"])
                self.assertNotIn("input a", job.dumps())
                self.assertEqual(self.submissions[0]["completion_window"], "24h")
                self.assertEqual(
                    self.submissions[0]["output_expires_after"]["seconds"], 172800
                )
                self.assertEqual((await job.cancel(client)).status, "cancelling")
                with self.assertRaisesRegex(InferenceError, "budget"):
                    RemoteJob.load(job.dumps(), owner=P.owner, output_budget=5119)
                finished = await RemoteJob.load(
                    job.dumps(), owner=P.owner, output_budget=5120
                ).poll(client)
                self.assertTrue(finished.terminal)
                self.assertEqual([i.id for i in finished.items], list("abcde"))
                self.assertEqual(
                    [i.result.text if i.result else i.error for i in finished.items],
                    ["A", "batch_expired", "C", "invalid", "unknown"],
                )
                self.assertEqual([i.id for i in finished.items if i.retryable], ["b"])
                for n in [0, 2, 3, 4]:
                    with self.assertRaisesRegex(InferenceError, "retry_not_allowed"):
                        await finished.retry_failed(client, [self.items[n]])
                with self.assertRaisesRegex(InferenceError, "retry_not_allowed"):
                    await finished.retry_failed(client, [BatchItem("b", "different")])
                await finished.retry_failed(client, [self.items[1]])
                self.assertEqual([r["custom_id"] for r in self.uploads[-1]], ["b"])
                self.assertEqual(len(self.submissions), 2)
                self.assertEqual(client.usage["attempts"], 8)

    async def test_duplicate_foreign_cancel_and_rejected_upload(self):
        with wire(self.peer):
            with self.assertRaisesRegex(InferenceError, "invalid_batch_item"):
                await submit_batch(P, self.items * 2)
            with self.assertRaisesRegex(InferenceError, "invalid_job"):
                await submit_batch(P, self.items, model="unknown")
            self.assertFalse(self.uploads)
            job = await submit_batch(P, self.items)
            self.status = "cancelled"
            self.err.append(
                {
                    "custom_id": "e",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "status": "failed",
                            "error": {"code": "server_error"},
                            "usage": {"total_tokens": 3},
                        },
                    },
                }
            )
            done = await job.poll(P)
            self.assertEqual(done.items[0].result.text, "A")
            billed = done.items[-1]
            self.assertFalse(billed.retryable)
            self.assertEqual(billed.result.usage, {"total_tokens": 3})
            with closing(sqlite3.connect(":memory:")) as db:
                writes = []
                self.assertEqual(
                    await done.consume(P, db, lambda _, item: writes.append(item.id)),
                    ("a", "c", "e"),
                )
                self.assertEqual(writes, ["a", "c"])
            for ident in ("a", "foreign"):
                self.err = [{"custom_id": ident, "error": {"code": "batch_expired"}}]
                with self.assertRaisesRegex(InferenceError, "invalid_batch_id"):
                    await job.poll(P)
            self.status = "reject"
            with self.assertRaisesRegex(InferenceError, "bad_request"):
                await submit_batch(P, self.items)
            self.assertEqual(self.deleted, ["/v1/files/file-batch"])


class LiveReportTests(unittest.IsolatedAsyncioTestCase):
    async def test_independent_voice_and_video(self):
        from importlib.util import find_spec

        if not find_spec("websockets"):
            self.skipTest("optional realtime extra")
        from test_realtime import PCM, frame, handshake, send
        from wire import loopback

        from examples.live_report import resume, submit, talk

        rows = []

        async def server(ws):
            await handshake(ws, rows)
            for _ in range(3):
                rows.append(json.loads(await ws.recv()))
            await send(ws, "response.created", response={"id": "old"})
            await frame(ws)
            for _ in range(2):
                rows.append(json.loads(await ws.recv()))
            await frame(ws)
            await send(
                ws, "response.done", response={"id": "old", "status": "cancelled"}
            )

        async def source():
            yield PCM

        player = AsyncMock(return_value=20)
        async with loopback(server):
            await talk(P, source(), player)
        player.assert_awaited_once_with(PCM)
        self.assertEqual(rows[-1]["audio_end_ms"], 20)
        metadata = {}

        def peer(req):
            if req.url.path == "/v1/files":
                return httpx2.Response(
                    200,
                    json={
                        "id": FILE.id,
                        "filename": "clip.mp4",
                        "purpose": "user_data",
                    },
                )
            if req.method == "POST":
                metadata.update(json.loads(req.content)["metadata"])
                return httpx2.Response(
                    200,
                    json=response(
                        model=ASTRA.model, metadata=metadata, status="queued"
                    ),
                )
            return httpx2.Response(
                200,
                json=response(
                    REQUEST,
                    OUTPUT,
                    message("observed"),
                    model=ASTRA.model,
                    metadata=metadata,
                ),
            )

        with wire(peer), tempfile.TemporaryDirectory() as directory:
            movie = Path(directory) / "clip.mp4"
            movie.write_bytes(b"synthetic")
            for second, answer in [(1.5, "observed"), (2.1, "目标时间附近没有帧证据")]:
                folder = Path(directory) / str(second)
                await submit(P, movie, second, folder)
                await resume(P, folder)
                await resume(P, folder)
                with closing(sqlite3.connect(folder / "reports.db")) as db:
                    self.assertEqual(
                        db.execute("SELECT answer FROM reports").fetchall(), [(answer,)]
                    )
