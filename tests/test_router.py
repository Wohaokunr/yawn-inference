import asyncio
import json
import unittest
from dataclasses import replace

import httpx2
from wire import wire

from yawn_inference import Client, InferenceError, Provider, Question, Request, decide

ROUTE = Provider("openrouter", "local").route("typesafe/jev-1.14")
CHOICE = Question("key", "Pick", choices=(True, "true", False))
PRED = Question("ok", "OK?")
SCORE = Question("size", "Rate", levels=("low", "high"))
A = {
    "type": "choice",
    "choice": "v0",
    "probabilities": {"v0": 0.51, "v1": 0.49, "v2": 0.0},
    "confidence": 0.93,
}


class Router(unittest.IsolatedAsyncioTestCase):
    async def test_named_mixed_batch(self):
        def receive(req):
            self.assertEqual(str(req.url), "https://openrouter.ai/api/v1/decisions")
            self.assertEqual(req.headers["authorization"], "Bearer local")
            body = json.loads(req.content)
            self.assertEqual(set(body), {"model", "state", "questions"})
            self.assertEqual(body["state"], {"a": [5]})
            self.assertEqual(
                body["questions"]["key"]["criteria"],
                {"v0": "true", "v1": '"true"', "v2": "false"},
            )
            self.assertEqual(body["questions"]["size"]["criteria"], ["low", "high"])
            return httpx2.Response(
                200,
                json={
                    "answers": {
                        "ok": {"type": "noul", "noul": 0.2},
                        "skip": {"type": "refusal"},
                        "size": {
                            "type": "score",
                            "score": 0.4,
                            "probabilities": {"1": 0.4, "0": 0.6},
                        },
                        "key": A,
                    },
                    "usage": {"input_tokens": 12, "output_tokens": 4},
                },
            )

        with wire(receive):
            d = await decide(
                ROUTE,
                {"a": [5]},
                questions=[SCORE, CHOICE, PRED, Question("skip", "?")],
            )
        self.assertEqual([x.value for x in d.answers], [0.4, True, 0.2, None])
        self.assertIsNone(d.values())
        self.assertEqual(d.usage["total_tokens"], 16)
        self.assertIsNone(d["key"].select(margin=0.1))
        self.assertIs(d["key"].select(margin=0.01), True)
        self.assertEqual(d["size"].probabilities[1].label, "high")

    async def test_incomplete_and_malformed(self):
        for fields in (
            {"confidence": None},
            {"probabilities": None},
            {"choice": "true"},
            {"probabilities": {"v0": 1}},
            {"probabilities": {"v0": 1, "v1": 1, "v2": 0}},
            {"choice": True},
            {"type": "multi_choice", "choices": ["v0"]},
        ):
            with wire(
                lambda req, fields=fields: httpx2.Response(
                    200, json={"answers": {"key": {**A, **fields}}}
                )
            ):
                d = await decide(ROUTE, "ok", questions=[CHOICE])
            self.assertIsNone(d["key"].select(margin=0))
            self.assertEqual(d.usage, {})
            if None not in fields.values():
                self.assertEqual(d["key"].type, "invalid")
        for text in ("{}", '{"ok":{},"key":{}}', '{"key":{},"key":{}}'):
            with (
                wire(
                    lambda req, text=text: httpx2.Response(
                        200, text='{"answers":' + text + "}"
                    )
                ),
                self.assertRaisesRegex(InferenceError, "invalid_decision"),
            ):
                await decide(ROUTE, "a", questions=[CHOICE])

    async def test_limits_and_no_implicit_conversion(self):
        target = Provider("routellm", "local").route("gpt-6-luna")
        calls = []

        def receive(req):
            calls.append(json.loads(req.content))
            rows = calls[-1]["questions"]
            self.assertEqual(str(req.url), "https://routellm.abacus.ai/v1/decisions")
            self.assertNotIn("prompt_cache_key", calls[-1])
            return httpx2.Response(
                200,
                json={
                    "answers": [
                        {"name": q["name"], "type": "predicate", "probability": 0.4}
                        for q in rows
                    ],
                    "usage": {"input_tokens": 5},
                },
            )

        with wire(receive):
            for n in (10, 11, 17, 32):
                qs = [Question(str(j), "private") for j in range(n)]
                if n == 10:
                    d = await decide(target, "private", questions=qs)
                    self.assertEqual(d.usage, {"prompt_tokens": 5})
                    self.assertEqual(len(d.answers), 10)
                else:
                    with self.assertRaisesRegex(InferenceError, "^question_limit_10$"):
                        await decide(target, "private", questions=qs)
            for route in (target, ROUTE):
                for msg in (
                    {"role": "system", "content": "test"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": "a", "function": {"name": "f", "arguments": "{}"}}
                        ],
                    },
                ):
                    with self.assertRaisesRegex(InferenceError, "unsupported_evidence"):
                        await decide(route, Request((msg,)), questions=[PRED])
            with self.assertRaisesRegex(InferenceError, "invalid_question"):
                await decide(ROUTE, "x", questions=[PRED, PRED])
            with self.assertRaisesRegex(InferenceError, "unsupported_evidence"):
                await decide(target, {"json": 123}, questions=[PRED])
        self.assertEqual(len(calls), 1)

    async def test_image_and_cancellation(self):
        event = asyncio.Event()

        async def receive(req):
            self.assertEqual(
                json.loads(req.content)["state"][0],
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA=="},
                },
            )
            event.set()
            await asyncio.Event().wait()

        image = Request(
            (
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,AA==",
                        }
                    ],
                },
            )
        )
        with wire(receive):
            with self.assertRaisesRegex(InferenceError, "unsupported_modality"):
                await decide(ROUTE, image, questions=[PRED])
            r = replace(ROUTE, modalities=frozenset({"image", "text"}))
            async with Client({"default": r}) as c:
                task = asyncio.create_task(c.decide(image, questions=[PRED]))
                await asyncio.wait_for(event.wait(), 2)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
