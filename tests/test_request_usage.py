import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from yawn_inference import (
    Client,
    Completion,
    Delta,
    InferenceError,
    Request,
    Route,
    collect_stream,
    combine_usage,
)


class RequestUsageTests(unittest.IsolatedAsyncioTestCase):
    def test_fallback_tally_preserves_zero_and_cannot_restore_unknown_counters(self):
        first = {"total_tokens": 4, "prompt_tokens": 3}
        usage = combine_usage(None, first)
        first.clear()
        self.assertEqual(usage, {"total_tokens": 4, "prompt_tokens": 3})
        usage = combine_usage(usage, {"prompt_tokens": 0})
        self.assertEqual(usage, {"prompt_tokens": 3})
        self.assertEqual(combine_usage(usage, {"total_tokens": 6}), {})
        self.assertEqual(combine_usage({}, {"total_tokens": 2}), {})

    async def test_retry_success_cannot_turn_unreported_usage_into_zero(self):
        class Transport:
            complete = AsyncMock(
                side_effect=[
                    InferenceError("server"),
                    Completion("ok", usage={"total_tokens": 5}),
                ]
            )

        async with Client(
            {"default": Route("m", "https://example.invalid", "k")},
            transport=Transport(),
            retries=1,
        ) as client:
            with patch("yawn_inference.client.asyncio.sleep", new_callable=AsyncMock):
                reply = await client.complete(Request(()))
            self.assertEqual(reply.text, "ok")
            self.assertEqual(reply.usage, {})
            self.assertEqual(client.usage, {"total_tokens": 5})

    async def test_failed_request_reports_only_counters_known_across_attempts(self):
        def aborted(**usage):
            choice = SimpleNamespace(message=SimpleNamespace(), finish_reason="aborted")
            return SimpleNamespace(choices=[choice], usage=usage)

        route = Route("deepseek-flash", "https://api.deepseek.com", "k")
        async with Client({"default": route}, retries=1) as client:
            with (
                patch.object(client, "_client", return_value=None),
                patch("yawn_inference.client.asyncio.sleep", new_callable=AsyncMock),
                patch(
                    "yawn_inference.transport.request_completion",
                    side_effect=[
                        aborted(total_tokens=6),
                        aborted(prompt_tokens=4, completion_tokens=1),
                        aborted(prompt_tokens=2),
                        aborted(prompt_tokens=3, completion_tokens=2),
                    ],
                ),
            ):
                for usage in ({"total_tokens": 11}, {"prompt_tokens": 5}):
                    with self.assertRaisesRegex(InferenceError, "server") as error:
                        await client.complete(Request(()))
                    self.assertEqual(error.exception.usage, usage)
                self.assertEqual(client.usage["total_tokens"], 16)
                self.assertEqual(client.usage["prompt_tokens"], 9)

    async def test_failed_native_stream_drains_usage_and_never_retries_after_it(self):
        class Stream:
            def __init__(self, finish):
                self.finish = finish
                self.close = AsyncMock()

            async def __aiter__(self):
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="{"),
                            finish_reason=self.finish,
                        )
                    ]
                )
                yield SimpleNamespace(choices=[], usage={"total_tokens": 6})

        route = Route("deepseek-flash", "https://api.deepseek.com", "k")
        request = Request((), response_format={"type": "json_object"})
        async with Client({"default": route}, retries=1) as client:
            for finish, kind in (("aborted", "server"), ("stop", "invalid_json")):
                stream = Stream(finish)
                preview = AsyncMock()
                with (
                    patch.object(client, "_client", return_value=None),
                    patch(
                        "yawn_inference.transport.request_completion",
                        return_value=stream,
                    ) as send,
                    self.assertRaisesRegex(InferenceError, kind) as error,
                ):
                    await collect_stream(client.stream(request), on_text=preview)
                send.assert_awaited_once()
                stream.close.assert_awaited_once()
                preview.assert_not_awaited()
                self.assertEqual(error.exception.usage, {"total_tokens": 6})
            self.assertEqual(client.usage, {"total_tokens": 12})

    async def test_collector_keeps_billed_usage_when_final_calls_are_invalid(self):
        async def events():
            yield Delta(finish="tool_calls")
            yield Delta(usage={"total_tokens": 5})

        with self.assertRaisesRegex(InferenceError, "invalid_tool_calls") as error:
            await collect_stream(events())
        self.assertEqual(error.exception.usage, {"total_tokens": 5})
