"""Exercise the public one-shot path through the normal SDK dispatch boundary."""

import asyncio
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from yawn_inference import (
    Endpoint,
    InferenceError,
    Request,
    Route,
    complete,
    request_params,
)


class OneShot(unittest.IsolatedAsyncioTestCase):
    async def test_route_and_native_request_use_the_same_dispatch(self):
        raw = NS(
            choices=[NS(message=NS(content="ok"), finish_reason="stop")],
            usage={"prompt_tokens": 4, "completion_tokens": 1},
        )
        send = AsyncMock(return_value=raw)
        sdk = NS(chat=NS(completions=NS(create=send)), close=AsyncMock())
        route = Route("m", "https://example.invalid", "test")
        counts = []
        native = Request(
            ({"role": "user", "content": "test"},),
            max_tokens=80,
            token_budget=100,
            input_reserve=30,
            on_attempt=lambda: counts.append(1),
        )
        with patch("yawn_inference.clients.new_client", return_value=sdk) as create:
            answer = await complete(route, "test")
            self.assertEqual(answer.text, "ok")
            self.assertEqual(answer.usage["total_tokens"], 5)
            self.assertEqual(send.await_args.kwargs["messages"], list(native.messages))
            await complete(route, native)
            self.assertEqual(send.await_args.kwargs["max_tokens"], 70)
            send.side_effect = TimeoutError
            with self.assertRaisesRegex(InferenceError, "timeout"):
                await complete(route, native)
            self.assertEqual(counts, [1, 1])
            self.assertEqual((create.call_count, sdk.close.await_count), (3, 3))
            self.assertFalse(create.call_args.kwargs["retry"])

    async def test_cancelled_exchange_keeps_its_own_diagnostics(self):
        ready = asyncio.Event()

        async def blocked():
            ready.set()
            await asyncio.Event().wait()
            return True

        ep = Endpoint(None, "m", 5)
        task = asyncio.create_task(ep.complete(Request((), current=blocked)))
        await ready.wait()
        with self.assertRaisesRegex(InferenceError, "endpoint_busy"):
            await anext(ep.stream(Request(())))
        self.assertEqual(ep.params["stream"], False)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        with self.assertRaisesRegex(InferenceError, "revoked"):
            await ep.complete(Request((), current=AsyncMock(return_value=False)))

    def test_diagnostics_and_protocol_controls(self):
        def encode(**options):
            return request_params(
                "m", Request((), **options), responses=True, stream=False
            )

        with self.assertWarnsRegex(UserWarning, "temperature"):
            params = encode(temperature=0.5, extra_body={"custom": True})
        self.assertNotIn("temperature", params)
        self.assertEqual(params["extra_body"], {"custom": True})
        params = encode(temperature=0.5, reasoning_effort="none", max_tokens=30)
        self.assertEqual(params["temperature"], 0.5)
        self.assertEqual(params["max_output_tokens"], 30)
        with self.assertWarnsRegex(UserWarning, "thinking"):
            self.assertNotIn("extra_body", encode(thinking="enabled"))
        for key in ("input", "model", "tools", "tool_choice", "store"):
            with self.assertRaisesRegex(InferenceError, "^conflicting_extra_body$"):
                encode(extra_body={key: "private"})
        with self.assertRaisesRegex(InferenceError, "tool_choice_requires_tools"):
            encode(tool_choice="required")

    def test_audio_is_chat_only_and_keeps_the_original_format(self):
        audio = {
            "type": "input_audio",
            "input_audio": {"data": "AA==", "format": "wav"},
        }
        req = Request(({"role": "user", "content": [audio]},))
        params = request_params("m", req, responses=False, stream=False)
        self.assertEqual(params["messages"][0]["content"], [audio])
        with self.assertRaisesRegex(InferenceError, "unsupported_modality"):
            request_params("m", req, responses=True, stream=False)

    async def test_unlisted_call_is_rejected_before_or_after_dispatch(self):
        read = {"type": "function", "function": {"name": "read"}}
        other = {"type": "function", "function": {"name": "write"}}
        call = NS(id="id", function=NS(name="write", arguments="{}"))
        send = AsyncMock(
            return_value=NS(
                choices=[NS(message=NS(tool_calls=[call]), finish_reason="tool_calls")]
            )
        )
        ep = Endpoint(NS(chat=NS(completions=NS(create=send))), "m", 1)
        with self.assertRaisesRegex(InferenceError, "invalid_tool_choice"):
            await ep.complete(Request((), (read,), tool_choice=other))
        send.assert_not_called()
        with self.assertRaisesRegex(InferenceError, "invalid_tool_calls"):
            await ep.complete(Request((), (read,)))
        send.assert_awaited_once()
