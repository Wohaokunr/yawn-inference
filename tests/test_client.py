import asyncio
import unittest

from yawn_inference import (
    Client,
    Completion,
    Delta,
    InferenceError,
    Request,
    Route,
    StreamCollector,
    message_result,
    response_deltas,
)


class Tests(unittest.IsolatedAsyncioTestCase):
    def test_reject_ambiguous_calls_in_complete_responses(self):
        from types import SimpleNamespace

        fn = SimpleNamespace(name="lookup", arguments="{}")
        call = SimpleNamespace(id="id1", function=fn)
        for batch in ([], [call, call], [SimpleNamespace(id="", function=fn)]):
            with self.assertRaisesRegex(InferenceError, "invalid_tool_calls"):
                message_result(SimpleNamespace(tool_calls=batch), "tool_calls")

    async def test_usage_before_terminal_error(self):
        from types import SimpleNamespace

        async def chunks():
            yield SimpleNamespace(
                type="response.failed", response={"usage": {"input_tokens": 7}}
            )

        stream = response_deltas(chunks(), responses=True, idle_timeout=1)
        delta = await anext(stream)
        self.assertEqual(delta.usage, {"prompt_tokens": 7})
        with self.assertRaisesRegex(InferenceError, "incomplete"):
            await anext(stream)

    async def test_isolation(self):
        class Transport:
            async def complete(self, route, request, timeout):
                return Completion(route.model, usage={"total_tokens": 3})

        a, b = [
            Client(
                {"default": Route(name, "https://example.invalid", name)},
                transport=Transport(),
            )
            for name in ("one", "two")
        ]
        request = Request(({"role": "user", "content": "query"},))
        async with a, b:
            outcomes = await asyncio.gather(a.complete(request), b.complete(request))
            self.assertEqual([r.text for r in outcomes], ["one", "two"])
            self.assertEqual(a.usage["total_tokens"], 3)
            self.assertEqual(b.usage["total_tokens"], 3)
            with self.assertRaises(InferenceError):
                await b.complete(Request((), modalities=frozenset({"audio"})))

    async def test_cancel(self):
        started = asyncio.Event()

        class Slow:
            async def complete(self, route, request, timeout):
                started.set()
                await asyncio.Event().wait()

        async with Client(
            {"default": Route("a", "https://example.invalid", "a")},
            transport=Slow(),
            retries=2,
        ) as client:
            task = asyncio.create_task(client.complete(Request(())))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

    async def test_reject_incomplete(self):
        state = StreamCollector()
        state.feed(Delta(index=0, call_id="a", name="calc", arguments="{"))
        with self.assertRaises(InferenceError):
            state.result()
        state.feed(Delta(finish="length"))
        self.assertEqual(state.result().calls, ())
