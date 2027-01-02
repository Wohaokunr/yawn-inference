import json
import unittest
from dataclasses import replace

import httpx
import httpx2
from wire import deepseek_wire, message, response, wire

from yawn_inference import (
    InferenceError,
    Provider,
    Question,
    RemoteJob,
    Request,
    background,
    code_interpreter,
    complete,
    decide,
    delete_file,
    file_info,
    ocr,
    search,
    synthesize,
    upload,
)


class Services(unittest.IsolatedAsyncioTestCase):
    async def test_exchange_search_only(self):
        chat = Provider("openai", "local", owner="A").route(
            "gpt-6-luna", api="responses", tools=False
        )
        judge = Provider("openrouter", "local").route("typesafe/jev-1.14")
        scan = Provider("mistral", "local")
        sent = []

        def receive(req):
            sent.append((str(req.url), json.loads(req.content)))
            if req.url.path.endswith("/responses"):
                return httpx2.Response(
                    200, json=response(message("ok"), usage={"total_tokens": 7})
                )
            return httpx2.Response(
                200,
                json={
                    "answers": {"ok": {"type": "noul", "noul": 0.7}},
                    "usage": {"total_tokens": 5},
                },
            )

        def direct(req):
            sent.append((str(req.url), json.loads(req.content)))
            if req.url.path.endswith("/ocr"):
                return httpx.Response(
                    200,
                    json={
                        "pages": [{"index": 0, "markdown": "A"}],
                        "usage_info": {"pages_processed": 1},
                    },
                )
            return httpx.Response(200, json={"id": "s", "type": "text", "results": []})

        with wire(receive), deepseek_wire(direct):
            for engine in ("deepseek", "perplexity"):
                reply = await complete(chat, "test")
                self.assertFalse(chat.tools)
                answer = await decide(judge, "test", questions=[Question("ok", "OK?")])
                doc = await ocr(scan, b"x", name="x.pdf", model="mistral-ocr-latest")
                hits = await search(Provider(engine, "local"), "test")
                self.assertEqual(
                    (reply.text, answer["ok"].value, doc.pages[0].text, hits.hits),
                    ("ok", 0.7, "A", ()),
                )
                self.assertEqual(
                    (reply.usage, answer.usage, doc.usage),
                    ({"total_tokens": 7}, {"total_tokens": 5}, {"ocr_pages": 1}),
                )
                self.assertEqual(
                    hits.usage, {"searches": 0} if engine == "deepseek" else {}
                )
            self.assertEqual(len(sent), 8)
            self.assertEqual(sent[:3], sent[4:7])
            self.assertNotEqual(sent[3], sent[7])
            with self.assertRaisesRegex(InferenceError, "unsupported_generation"):
                await complete(scan.route("fake"), "test")
            with self.assertRaisesRegex(InferenceError, "unsupported_provider"):
                await synthesize(scan, "test")
            self.assertEqual(len(sent), 8)

    async def test_bound_file_job_and_hosted_grant(self):
        root = Provider("openai", "local", owner="one")
        others = (
            replace(root, key="different"),
            replace(root, base_url="https://mirror.invalid/v1"),
        )
        sent = []

        def receive(req):
            sent.append(req.url.path)
            if req.url.path.endswith("responses"):
                data = json.loads(req.content)
                return httpx2.Response(
                    200,
                    json=response(
                        status="queued", model=data["model"], metadata=data["metadata"]
                    ),
                )
            if "containers" in req.url.path:
                return httpx2.Response(200, json={"id": "cntr_1", "deleted": True})
            return httpx2.Response(
                200,
                json={
                    "id": "file-1",
                    "filename": "x.txt",
                    "purpose": "user_data",
                    "deleted": True,
                },
            )

        with wire(receive):
            file = await upload(root, b"x", name="x.txt")
            job = await background(root, "test")
            saved = job.dumps()
            self.assertNotIn("local", saved)
            job = RemoteJob.load(saved, owner="one", output_budget=2048)
            old = json.loads(saved)
            old.pop("identity")
            old["version"] = 1
            legacy = json.dumps(old)
            with self.assertRaisesRegex(InferenceError, "original_provider_required"):
                RemoteJob.load(legacy, owner="one", output_budget=2048)
            migrated = RemoteJob.load(
                legacy, owner="one", output_budget=2048, original=root
            )
            self.assertEqual(migrated.identity, job.identity)
            async with code_interpreter(root) as box:
                for other in others:
                    with self.assertRaisesRegex(InferenceError, "wrong_endpoint"):
                        await job.poll(other)
                    with self.assertRaisesRegex(InferenceError, "wrong_endpoint"):
                        await file_info(other, file)
                    with self.assertRaisesRegex(InferenceError, "wrong_endpoint"):
                        await delete_file(other, file)
                    with self.assertRaisesRegex(InferenceError, "wrong_endpoint"):
                        await complete(
                            other.route("gpt-6-luna", api="responses"),
                            Request((), hosted=(box.tool,), owner="one"),
                        )
                self.assertEqual(len(sent), 3)
            await delete_file(root, file)
            self.assertEqual(file.state, "deleted")
            self.assertEqual(len(sent), 5)
