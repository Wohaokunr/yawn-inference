import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from yawn_inference import (
    Client,
    ClientPool,
    Completion,
    Delta,
    Endpoint,
    InferenceError,
    Request,
    Route,
    collect_stream,
    combine_usage,
    request_params,
)


class RequestUsageTests(unittest.IsolatedAsyncioTestCase):
    def test_extra_body_cannot_override_an_offered_output_cap(self):
        for name in ("max_tokens", "max_output_tokens", "max_completion_tokens"):
            extra = {"custom": 1}
            request = Request((), token_budget=9, input_reserve=4, extra_body=extra)
            params = request_params("m", request, responses=False, stream=False)
            extra[name] = 99
            self.assertEqual(params["max_tokens"], 5)
            self.assertEqual(params["extra_body"], {"custom": 1})
            for responses in (False, True):
                with self.assertRaisesRegex(InferenceError, "bad_request"):
                    request_params("m", request, responses=responses, stream=True)

    async def test_pool_and_stream_wait_for_close_before_propagating_cancellation(self):
        class Resource:
            def __init__(self):
                self.started = asyncio.Event()
                self.release = asyncio.Event()
                self.closed = 0

            async def close(self):
                self.started.set()
                await self.release.wait()
                self.closed += 1

            async def __aiter__(self):
                yield SimpleNamespace(choices=[], usage={"total_tokens": 1})

        for streaming in (False, True):
            resource = Resource()
            if streaming:
                with patch(
                    "yawn_inference.transport.request_completion", return_value=resource
                ):
                    stream = Endpoint(None, "m", 1).stream(Request(()))
                    await anext(stream)
                closing = asyncio.create_task(stream.aclose())
            else:
                pool = ClientPool()
                with patch("yawn_inference.clients.new_client", return_value=resource):
                    pool.get(
                        "test",
                        "https://example.invalid",
                        "test",
                        proxy=None,
                        retry=False,
                    )
                closing = asyncio.create_task(pool.close())
            await asyncio.wait_for(resource.started.wait(), 1)
            try:
                for _ in range(2):
                    closing.cancel()
                    await asyncio.sleep(0)
                    self.assertFalse(closing.done())
            finally:
                resource.release.set()
            with self.assertRaises(asyncio.CancelledError):
                await closing
            self.assertEqual(resource.closed, 1)

    def test_fallback_tally_preserves_zero_and_cannot_restore_unknown_counters(self):
        first = {"total_tokens": 4, "prompt_tokens": 3}
        usage = combine_usage(None, first)
        first.clear()
        self.assertEqual(usage, {"total_tokens": 4, "prompt_tokens": 3})
        usage = combine_usage(usage, {"prompt_tokens": 0})
        self.assertEqual(usage, {"prompt_tokens": 3, "reported_tokens": 4})
        later = combine_usage(usage, {"total_tokens": 6})
        self.assertEqual(later, {"reported_tokens": 10})
        self.assertEqual(combine_usage(later, {}), later)
        self.assertEqual(combine_usage({}, {"total_tokens": 2}), {"reported_tokens": 2})
        self.assertEqual(combine_usage({}, {}), {})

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
            self.assertEqual(reply.usage, {"reported_tokens": 5})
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
                for usage in (
                    {"total_tokens": 11},
                    {"prompt_tokens": 5, "reported_tokens": 5},
                ):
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

    async def test_stream_retry_sums_only_known_counts(self):
        class Stream:
            def __init__(self, failure=None):
                self.failure = failure
                self.close = AsyncMock()

            async def __aiter__(self):
                if self.failure:
                    raise self.failure
                for total in (3, 5):
                    yield SimpleNamespace(choices=[], usage={"total_tokens": total})
                choice = SimpleNamespace(
                    delta=SimpleNamespace(content="ok"), finish_reason="stop"
                )
                yield SimpleNamespace(choices=[choice])

        billed = InferenceError("server", usage={"total_tokens": 2, "prompt_tokens": 1})
        partial = InferenceError("server", usage={"prompt_tokens": 3})
        failed, success = Stream(billed), Stream()
        route = Route("m", "https://example.invalid", "k")
        async with Client({"default": route}, retries=1) as client:
            with (
                patch.object(client, "_client", return_value=None),
                patch("yawn_inference.client.asyncio.sleep", new_callable=AsyncMock),
                patch(
                    "yawn_inference.transport.request_completion",
                    side_effect=[failed, success, billed, partial],
                ),
            ):
                reply = await collect_stream(client.stream(Request(())))
                self.assertEqual(reply.usage, {"total_tokens": 7})
                with self.assertRaisesRegex(InferenceError, "server") as error:
                    await collect_stream(client.stream(Request(())))
                self.assertEqual(
                    error.exception.usage, {"prompt_tokens": 4, "reported_tokens": 2}
                )
                self.assertEqual(client.usage, {"total_tokens": 9, "prompt_tokens": 5})
                failed.close.assert_awaited_once()
                success.close.assert_awaited_once()

    async def test_stream_retry_without_a_final_charge_preserves_the_lower_bound(self):
        class Stream:
            def __init__(self, snapshots):
                self.snapshots = snapshots
                self.close = AsyncMock()

            async def __aiter__(self):
                choice = SimpleNamespace(
                    delta=SimpleNamespace(content="ok"), finish_reason="stop"
                )
                yield SimpleNamespace(choices=[choice])
                for usage in self.snapshots:
                    yield SimpleNamespace(choices=[], usage=usage)

        billed = InferenceError("server", usage={"total_tokens": 3})
        route = Route("m", "https://example.invalid", "k")
        async with Client({"default": route}, retries=1) as client:
            with (
                patch.object(client, "_client", return_value=None),
                patch("yawn_inference.client.asyncio.sleep", new_callable=AsyncMock),
                patch(
                    "yawn_inference.transport.request_completion",
                    side_effect=[
                        billed,
                        Stream([]),
                        billed,
                        Stream([{"prompt_tokens": 2}, {"total_tokens": 5}]),
                    ],
                ),
            ):
                partial = await collect_stream(client.stream(Request(())))
                exact = await collect_stream(client.stream(Request(())))
            self.assertEqual(partial.usage, {"reported_tokens": 3})
            self.assertEqual(exact.usage, {"total_tokens": 8})
            self.assertEqual(client.usage["total_tokens"], 11)

    async def test_cancel_during_stream_retry_keeps_reported_charge(self):
        route = Route("m", "https://example.invalid", "k")
        async with Client({"default": route}, retries=1) as client:
            with (
                patch.object(client, "_client", return_value=None),
                patch(
                    "yawn_inference.client.asyncio.sleep",
                    side_effect=asyncio.CancelledError,
                ),
                patch(
                    "yawn_inference.transport.request_completion",
                    side_effect=InferenceError("server", usage={"total_tokens": 2}),
                ) as send,
                self.assertRaises(asyncio.CancelledError),
            ):
                await collect_stream(client.stream(Request(())))
            send.assert_awaited_once()
            self.assertEqual(client.usage, {"total_tokens": 2})

    async def test_collector_keeps_billed_usage_when_final_calls_are_invalid(self):
        async def events():
            yield Delta(finish="tool_calls")
            yield Delta(usage={"total_tokens": 5})

        with self.assertRaisesRegex(InferenceError, "invalid_tool_calls") as error:
            await collect_stream(events())
        self.assertEqual(error.exception.usage, {"total_tokens": 5})

    async def test_capped_stream_and_chat_share_the_same_retry_offer(self):
        route = Route("m", "https://example.invalid", "k")
        for streaming in (False, True):
            async with Client({"default": route}, retries=3) as client:
                request = Request((), max_tokens=4, token_budget=5)
                with (
                    patch.object(client, "_client", return_value=None),
                    patch(
                        "yawn_inference.client.asyncio.sleep", new_callable=AsyncMock
                    ),
                    patch(
                        "yawn_inference.transport.request_completion",
                        side_effect=InferenceError("server", usage={"total_tokens": 2}),
                    ) as send,
                    self.assertRaisesRegex(InferenceError, "budget") as error,
                ):
                    if streaming:
                        await collect_stream(client.stream(request))
                    else:
                        await client.complete(request)
                self.assertEqual(
                    [call.args[1]["max_tokens"] for call in send.await_args_list],
                    [4, 3, 1],
                )
                self.assertEqual(error.exception.usage, {"total_tokens": 6})
                self.assertEqual(client.usage, {"total_tokens": 6})
                self.assertEqual(request.max_tokens, 4)

    async def test_same_prompt_must_fit_again_before_retry(self):
        class Transport:
            complete = AsyncMock(
                side_effect=InferenceError("server", usage={"total_tokens": 7})
            )

        async with Client(
            {"default": Route("m", "https://example.invalid", "k")},
            transport=Transport(),
            retries=1,
        ) as client:
            with self.assertRaisesRegex(InferenceError, "budget") as error:
                await client.complete(Request((), token_budget=10, input_reserve=7))
            self.assertEqual(error.exception.usage, {"total_tokens": 7})
            Transport.complete.assert_awaited_once()

    async def test_retry_guard_timeout_preserves_exact_prior_usage(self):
        billed = {"total_tokens": 3, "prompt_tokens": 2, "completion_tokens": 1}
        route = Route("m", "https://example.invalid", "k")
        for mode in ("custom", "sdk", "stream"):

            class Transport:
                complete = AsyncMock(side_effect=InferenceError("server", usage=billed))

            transport = Transport() if mode == "custom" else None
            current = AsyncMock(side_effect=[True, asyncio.TimeoutError, True])
            request = Request((), token_budget=10, current=current)
            async with Client(
                {"default": route}, transport=transport, retries=2
            ) as client:
                with (
                    patch.object(client, "_client", return_value=None),
                    patch(
                        "yawn_inference.client.asyncio.sleep", new_callable=AsyncMock
                    ),
                    patch(
                        "yawn_inference.transport.request_completion",
                        Transport.complete,
                    ),
                    self.assertRaisesRegex(InferenceError, "timeout") as error,
                ):
                    if mode == "stream":
                        await collect_stream(client.stream(request))
                    else:
                        await client.complete(request)
                Transport.complete.assert_awaited_once()
                self.assertEqual(error.exception.usage, billed)
                self.assertEqual(client.usage, billed)

    async def test_rejected_retry_keeps_prior_charge(self):
        class Transport:
            complete = AsyncMock(
                side_effect=InferenceError("server", usage={"total_tokens": 2})
            )

        async with Client(
            {"default": Route("m", "https://example.invalid", "k")},
            transport=Transport(),
            retries=1,
        ) as client:
            with (
                patch("yawn_inference.client.asyncio.sleep", new_callable=AsyncMock),
                self.assertRaisesRegex(InferenceError, "revoked") as error,
            ):
                await client.complete(
                    Request(
                        (), token_budget=5, current=AsyncMock(side_effect=[True, False])
                    )
                )
            self.assertEqual(error.exception.usage, {"total_tokens": 2})
            Transport.complete.assert_awaited_once()
