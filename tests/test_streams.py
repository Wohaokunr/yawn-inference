import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from yawn_inference import (
    Client,
    Delta,
    Endpoint,
    InferenceError,
    Request,
    Route,
    StreamCollector,
    collect_stream,
    response_deltas,
    usage_tokens,
)


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_responses_terminal_event_matches_nonstreaming_completion(self):
        from yawn_inference.openai import response_completion

        text = SimpleNamespace(type="output_text", text="Looking up")
        message = SimpleNamespace(
            type="message", content=[text], model_dump=lambda **_: {}
        )
        call = SimpleNamespace(
            type="function_call",
            call_id="c",
            name="read",
            arguments="{}",
            model_dump=lambda **_: {},
        )

        async def chunks(response):
            yield SimpleNamespace(type=f"response.{response.status}", response=response)

        for reason in (None, "max_output_tokens", "content_filter"):
            with self.subTest(reason=reason):
                final = SimpleNamespace(
                    status="incomplete" if reason else "completed",
                    incomplete_details=SimpleNamespace(reason=reason)
                    if reason
                    else None,
                    output=[message, call],
                    usage={"total_tokens": 7},
                )
                stream = response_deltas(chunks(final), responses=True, idle_timeout=1)
                result = await collect_stream(stream)
                self.assertEqual(result, response_completion(final, final.usage))
                if reason:
                    self.assertFalse(result.calls)
                    self.assertIsNone(result.continuation)
        final.incomplete_details = None
        with self.assertRaisesRegex(InferenceError, "incomplete"):
            await collect_stream(
                response_deltas(chunks(final), responses=True, idle_timeout=1)
            )

    async def test_refused_stream_never_exposes_a_call(self):
        async def chunks():
            call = SimpleNamespace(
                index=0,
                id="abc",
                function=SimpleNamespace(name="write", arguments="{}"),
            )
            for delta, finish in [
                (SimpleNamespace(tool_calls=[call]), None),
                (SimpleNamespace(refusal="blocked"), "tool_calls"),
            ]:
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=delta, finish_reason=finish)]
                )

        state = StreamCollector()
        async for part in response_deltas(chunks(), responses=False, idle_timeout=1):
            state.feed(part)
        self.assertEqual(state.result().finish, "content_filter")
        self.assertEqual(state.result().calls, ())

    async def test_disabled_responses_call_keeps_usage_and_closes_stream(self):
        call = SimpleNamespace(
            type="function_call",
            call_id="c",
            name="write",
            arguments="{}",
            model_dump=lambda **_: {},
        )
        final = SimpleNamespace(
            status="completed",
            incomplete_details=None,
            output=[call],
            usage={"input_tokens": 3, "output_tokens": 2},
        )

        class Stream:
            close = AsyncMock()

            async def __aiter__(self):
                yield SimpleNamespace(type="response.completed", response=final)

        endpoint = Endpoint(None, "model", 1, responses=True)
        with (
            patch("yawn_inference.transport.request_completion", return_value=Stream()),
            self.assertRaisesRegex(InferenceError, "invalid_tool_calls"),
        ):
            await collect_stream(endpoint.stream(Request(())))
        Stream.close.assert_awaited_once()
        self.assertEqual(endpoint.usage["total_tokens"], 5)

    def test_arguments_require_an_index(self):
        for index in (None, True, -1):
            with self.assertRaises(InferenceError):
                StreamCollector().feed(Delta(index=index, arguments="{}"))

    def test_incomplete_usage_does_not_mean_zero(self):
        def usage(**fields):
            return usage_tokens({"usage": fields}).get("total_tokens")

        self.assertEqual(usage(input_tokens=3, output_tokens=4), 7)
        self.assertEqual(usage(prompt_tokens=0, completion_tokens=0), 0)
        self.assertIsNone(usage(input_tokens=4))
        self.assertIsNone(usage(total_tokens=True))

    async def test_stream_retry_and_cumulative_usage(self):
        class Stream:
            def __init__(self, failure):
                self.failure = failure
                self.close = AsyncMock()

            async def __aiter__(self):
                if self.failure == "early":
                    raise InferenceError("connection")
                for total in (3, 5):
                    yield SimpleNamespace(usage={"total_tokens": total}, choices=[])
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="ok"), finish_reason="stop"
                        )
                    ]
                )
                if self.failure:
                    raise InferenceError("connection")

        first, second, third = Stream("early"), Stream(None), Stream("late")
        client = Client(
            {"default": Route("m", "https://example.invalid", "k")}, retries=1
        )
        with (
            patch.object(client, "_client", return_value=None),
            patch(
                "yawn_inference.transport.request_completion",
                side_effect=[first, second, third],
            ) as request,
            patch("yawn_inference.client.asyncio.sleep", new_callable=AsyncMock),
        ):
            self.assertEqual(
                "".join([part.text async for part in client.stream(Request(()))]), "ok"
            )
            self.assertEqual(client.usage["total_tokens"], 5)
            self.assertTrue(
                request.call_args.args[1]["stream_options"]["include_usage"]
            )
            with self.assertRaisesRegex(InferenceError, "connection"):
                async for _ in client.stream(Request(())):
                    pass
            self.assertEqual(request.await_count, 3)
            self.assertEqual(client.usage["total_tokens"], 10)
            for stream in (first, second, third):
                stream.close.assert_awaited_once()

    def test_tool_choice_fallback_preserves_restrictions(self):
        from yawn_inference.openai import tool_choice_unsupported, without_tool_choice

        tools = [
            {"type": "function", "function": {"name": name}}
            for name in ("finish", "web")
        ]
        self.assertEqual(without_tool_choice(tools, "none"), [])
        self.assertEqual(without_tool_choice(tools, tools[0]), tools[:1])
        self.assertEqual(without_tool_choice(tools, "auto"), tools)
        self.assertTrue(
            tool_choice_unsupported(Exception("tool_choice is not supported"))
        )
        self.assertFalse(tool_choice_unsupported(Exception("rate limit")))
