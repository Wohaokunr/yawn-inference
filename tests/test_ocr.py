import asyncio
import json
import unittest

import httpx
from wire import deepseek_wire

from yawn_inference import Client, InferenceError, Provider, ocr

M = Provider("mistral", "local")
D = Provider("deepseek", "local")
MODEL = "mistral-ocr-latest"


def read(doc):
    return [(p.index, p.text) for p in doc.pages]


class OCR(unittest.IsolatedAsyncioTestCase):
    async def test_original_pages_and_usage(self):
        calls = []

        def receive(req):
            calls.append(str(req.url))
            self.assertEqual(req.headers["authorization"], "Bearer local")
            if req.url.host == "api.deepseek.com":
                self.assertIn(
                    b"multipart/form-data", req.headers["content-type"].encode()
                )
                return httpx.Response(
                    200,
                    json={
                        "id": "d",
                        "purpose": "text_recognition",
                        "page_count": 1,
                        "pages": [
                            {"index": 0, "text": "title", "finish_reason": "stop"}
                        ],
                    },
                )
            data = json.loads(req.content)
            self.assertEqual(data["model"], MODEL)
            doc = data["document"]
            if doc["type"] == "image_url":
                self.assertEqual(doc["image_url"], "data:image/png;base64,AA==")
                return httpx.Response(
                    200, json={"pages": [{"index": 0, "markdown": "title"}]}
                )
            self.assertEqual(
                doc,
                {
                    "type": "document_url",
                    "document_url": "data:application/pdf;base64,AA==",
                },
            )
            self.assertEqual(data["pages"], [2, 7])
            return httpx.Response(
                200,
                json={
                    "pages": [
                        {"index": 7, "markdown": "# headline"},
                        {
                            "index": 2,
                            "markdown": "value",
                            "confidence_scores": {"average_page_confidence_score": 0.8},
                        },
                    ],
                    "usage_info": {"pages_processed": 2},
                },
            )

        with deepseek_wire(receive):
            first = await ocr(D, b"x", name="a.png")
            self.assertIs(first.pages[0].truncated, False)
            self.assertEqual(first.pages[0].format, "text")
            async with Client(M) as client:
                second = await ocr(client, b"\0", name="a.png", model=MODEL)
                self.assertEqual(read(first), read(second))
                self.assertEqual(second.usage, {})
                third = await ocr(
                    client, b"\0", name="a.pdf", model=MODEL, pages=(2, 7)
                )
                self.assertEqual(read(third), [(2, "value"), (7, "# headline")])
                self.assertEqual(third.pages[0].confidence, 0.8)
                self.assertIsNone(third.pages[1].confidence)
                self.assertIsNone(third.id)
                self.assertIsNone(third.pages[0].truncated)
                self.assertEqual(third.pages[1].format, "markdown")
                self.assertEqual(client.usage, {"ocr_pages": 2, "attempts": 2})
        self.assertEqual(
            calls,
            ["https://api.deepseek.com/v1/tools/ocr"]
            + ["https://api.mistral.ai/v1/ocr"] * 2,
        )

    async def test_preflight_invalid_and_cancel(self):
        with deepseek_wire(None) as clients:
            for p, opts in (
                (D, {"model": "fake"}),
                (M, {}),
                (M, {"model": MODEL, "pages": (2, 2)}),
                (M, {"model": MODEL, "purpose": "rich_layout_recognition"}),
            ):
                with self.assertRaises(InferenceError):
                    await ocr(p, b"x", name="a.pdf", **opts)
            self.assertEqual(clients, [])
        for indices, count in [
            ([0, 0], 2),
            ([True], 1),
            ([0], 2),
            ([-1], 1),
            ([1], 1),
            ([], 0),
        ]:
            raw = {
                "pages": [{"index": n, "markdown": "text"} for n in indices],
                "usage_info": {"pages_processed": count},
            }
            with (
                deepseek_wire(lambda req, raw=raw: httpx.Response(200, json=raw)),
                self.assertRaisesRegex(InferenceError, "invalid_ocr"),
            ):
                await ocr(M, b"x", name="a.pdf", model=MODEL, pages=(0,))
        for provider, model in ((D, None), (M, MODEL)):
            event = asyncio.Event()

            async def block(req, event=event):
                event.set()
                await asyncio.Event().wait()

            with deepseek_wire(block):
                task = asyncio.create_task(
                    ocr(provider, b"pdf", name="a.pdf", model=model)
                )
                await asyncio.wait_for(event.wait(), 2)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
