import asyncio
import json
import unittest
from unittest.mock import AsyncMock

import httpx2
from wire import FLASH, LUNA, wire

from yawn_inference import Client, InferenceError, Question, Request, decide

USAGE = {
    "input_tokens": 14,
    "output_tokens": 2,
    "total_tokens": 16,
    "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 4},
}
Q = Question("next", "Which action?", choices=("answer", "wait"))
A = {
    "name": "next",
    "type": "choice",
    "choice": "answer",
    "confidence": 0.8,
    "probabilities": [
        {"value": "answer", "probability": 0.51},
        {"value": "wait", "probability": 0.49},
    ],
}


def result(*answers):
    return httpx2.Response(
        200, json={"model": LUNA.model, "answers": answers, "usage": USAGE}
    )


class Decisions(unittest.IsolatedAsyncioTestCase):
    async def test_independent_questions_and_cache_partition(self):
        requests = []

        def receive(req):
            assert req.url.path == "/v1/decisions"
            body = json.loads(req.content)
            requests.append(body)
            if len(requests) > 1:
                return result(
                    {"name": "eligible", "type": "predicate", "probability": 0.85}
                )
            return result(
                {"type": "refusal", "name": "ok"},
                A,
                {
                    "name": "degree",
                    "type": "score",
                    "score": 0.8,
                    "confidence": 0.74,
                    "probabilities": [
                        {"value": 0, "label": "lo", "probability": 0.2},
                        {"value": 1, "label": "hi", "probability": 0.8},
                    ],
                },
            )

        evidence = Request(
            (
                {
                    "role": "user",
                    "content": [
                        {"type": "input_json", "data": {"project": [1]}},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.org/test.png"},
                        },
                    ],
                },
                {
                    "type": "custom_tool_call",
                    "name": "look",
                    "input": "?",
                    "call_id": "a",
                },
                {"type": "custom_tool_call_output", "output": "data", "call_id": "a"},
                {"role": "assistant", "content": "OK", "phase": "final_answer"},
            )
        )
        with wire(receive) as clients:
            async with Client({"default": LUNA}) as client:
                batch = await client.decide(
                    evidence,
                    questions=[
                        Q,
                        Question("ok", "OK?"),
                        Question("degree", "severity", levels=("lo", "hi")),
                    ],
                )
                self.assertEqual(
                    (len(requests), len(requests[0]["questions"]), batch.attempts),
                    (1, 3, 1),
                )
                self.assertIsNone(batch.values())
                self.assertEqual(batch["ok"].type, "refusal")
                self.assertEqual(batch["degree"].value, 0.8)
                self.assertEqual(batch["next"].value, "answer")
                self.assertIsNone(batch["next"].select(margin=0.1))
                self.assertEqual(batch["next"].select(margin=0.01), "answer")
                self.assertEqual(batch.usage["total_tokens"], 16)
                self.assertEqual(batch.usage["cached_tokens"], 3)
                self.assertEqual(batch.usage["cache_write_tokens"], 4)
                again = await client.decide(
                    evidence, questions=[Question("eligible", "eligible?")]
                )
                self.assertEqual(again.values(), {"eligible": 0.85})
                self.assertEqual(client.usage["total_tokens"], 32)
            self.assertEqual(len(clients), 1)
        self.assertEqual(
            requests[0]["prompt_cache_key"], requests[1]["prompt_cache_key"]
        )
        self.assertEqual(
            requests[0]["input"][0]["content"][0]["data"], {"project": [1]}
        )
        self.assertEqual(requests[0]["input"][1]["call_id"], "a")
        self.assertEqual(requests[0]["input"][3]["phase"], "final_answer")

    async def test_invalid_or_ambiguous_answers(self):
        for invalid in (
            {"choice": "another"},
            {"type": "score"},
            {"confidence": 1.1},
            {"probabilities": [{"value": "wait", "probability": -1}]},
        ):
            with wire(lambda _, fields=invalid: result({**A, **fields})):
                decision = await decide(LUNA, {"task": "test"}, questions=[Q])
                self.assertEqual(decision["next"].type, "invalid")
                self.assertIsNone(decision.values())
        for answers in ([], [A, A], [dict(A, name="other")]):
            with (
                wire(lambda _, rows=answers: result(*rows)),
                self.assertRaisesRegex(InferenceError, "invalid_decision") as err,
            ):
                await decide(LUNA, "text", questions=[Q])
            self.assertEqual(err.exception.usage["total_tokens"], 16)
        with wire(lambda _: result({"type": "score", "name": "s", "score": 2})):
            self.assertEqual(
                (
                    await decide(
                        LUNA, "test", questions=[Question("s", "s?", levels=("a", "b"))]
                    )
                )["s"].type,
                "invalid",
            )

    async def test_no_transport_on_invalid_request_and_cancel_in_flight(self):
        entered = asyncio.Event()
        exited = asyncio.Event()

        async def block(req):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                exited.set()

        with wire(block):
            for questions in (
                [],
                [Q, Q],
                [Q] * 401,
                [Question("x", "?", choices=("one", "one"))],
                [Question("x", "?", levels=("only",))],
            ):
                with self.assertRaises(InferenceError):
                    await decide(LUNA, "test", questions=questions)
            with self.assertRaisesRegex(InferenceError, "unsupported_decisions"):
                await decide(FLASH, "test", questions=[Q])
            with self.assertRaisesRegex(InferenceError, "revoked"):
                await decide(
                    LUNA,
                    Request((), current=AsyncMock(return_value=False)),
                    questions=[Q],
                )
            self.assertFalse(entered.is_set())
            task = asyncio.create_task(decide(LUNA, "test", questions=[Q]))
            await asyncio.wait_for(entered.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(exited.is_set())

    async def test_position_only_or_fully_named(self):
        questions = (Question("first", "?"), Question("second", "?"))
        rows = ({"type": "predicate", "probability": 0.6}, {"type": "refusal"})
        with wire(lambda _: result(*rows)):
            d = await decide(LUNA, "hello", questions=questions)
            self.assertEqual(
                [(a.name, a.value) for a in d.answers],
                [("first", 0.6), ("second", None)],
            )
        for answers in (rows[:1], (dict(rows[1], name="second"), rows[0])):
            with (
                wire(lambda _, answers=answers: result(*answers)),
                self.assertRaisesRegex(InferenceError, "invalid_decision") as err,
            ):
                await decide(LUNA, "hello", questions=questions)
            self.assertEqual(err.exception.usage["total_tokens"], 16)

    async def test_restricted_state_does_not_drop_cache_boundary(self):
        from yawn_inference import Provider

        part = {
            "type": "text",
            "text": "test",
            "prompt_cache_breakpoint": {"mode": "explicit"},
        }
        evidence = Request(({"role": "user", "content": [part]},))
        seen = []
        with wire(lambda req: seen.append(req)):
            for name in ("routellm", "openrouter"):
                with self.assertRaisesRegex(InferenceError, "unsupported_evidence"):
                    await decide(
                        Provider(name, "local").route("gpt-6-luna"),
                        evidence,
                        questions=[Q],
                    )
        self.assertFalse(seen)
