import asyncio
import unittest
from unittest.mock import AsyncMock

from yawn_inference import (
    Client,
    Completion,
    Delta,
    Endpoint,
    InferenceError,
    Invocation,
    Request,
    Route,
    StreamCollector,
    message_result,
    response_deltas,
)


class OfflineTransport:
    def __init__(self, send: AsyncMock):
        self.complete = send


class Tests(unittest.IsolatedAsyncioTestCase):
    def test_interrupted_chat_drops_calls_and_private_state_in_both_modes(self):
        from types import SimpleNamespace

        call = SimpleNamespace(
            id="id", function=SimpleNamespace(name="write", arguments="{")
        )
        message = SimpleNamespace(content="partial", tool_calls=[call])
        for finish in ("length", "content_filter"):
            state = StreamCollector()
            state.feed(
                Delta(
                    text="partial", index=0, call_id="id", name="write", arguments="{"
                )
            )
            state.feed(Delta(finish=finish, continuation=object()))
            result = message_result(message, finish)
            self.assertEqual(result, state.result())
            self.assertFalse(result.calls)
            self.assertIsNone(result.continuation)
            self.assertIsNone(state.result().continuation)

    def test_edited_turn_cannot_reintroduce_old_calls_from_continuation(self):
        from openai.types.responses import Response

        from yawn_inference import assistant_payload
        from yawn_inference.openai import input_items, response_completion

        old = {
            "type": "function_call",
            "name": "read",
            "call_id": "id",
            "arguments": '{"k":1}',
        }
        raw = Response.model_construct(
            status="completed", incomplete_details=None, output=[old]
        )
        state = response_completion(raw, {}, scope="a").continuation
        turn = assistant_payload(
            "", [("id", "read", old["arguments"])], continuation=state
        )
        self.assertEqual(input_items([turn], scope="a"), [old])
        turn["tool_calls"][0]["function"]["arguments"] = "{}"
        changed = assistant_payload("", [("id", "read", "{}")], continuation=state)
        for payload in (turn, changed):
            self.assertEqual(
                input_items([payload], scope="a"), [{**old, "arguments": "{}"}]
            )
        cleared = assistant_payload("", [], continuation=state)
        self.assertEqual(input_items([cleared], scope="a"), [])

    async def test_retry_usage_is_per_request_and_counts_each_bill_once(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        def raw(finish, **usage):
            msg = SimpleNamespace(content="ok")
            choice = SimpleNamespace(message=msg, finish_reason=finish)
            return SimpleNamespace(choices=[choice], usage=usage)

        route = Route("deepseek-flash", "https://api.deepseek.com", "k")
        async with Client({"default": route}, retries=1) as client:
            with (
                patch.object(client, "_client", return_value=None),
                patch("yawn_inference.client.asyncio.sleep", new_callable=AsyncMock),
                patch(
                    "yawn_inference.transport.request_completion",
                    side_effect=[
                        raw("aborted", total_tokens=6),
                        raw("stop", prompt_tokens=3, completion_tokens=1),
                        raw("stop", total_tokens=2),
                    ],
                ),
            ):
                attempts = []
                first = await client.complete(
                    Request((), on_attempt=lambda: attempts.append(1))
                )
                second = await client.complete(Request(()))
                self.assertEqual(attempts, [1, 1])
            self.assertEqual(first.usage, {"total_tokens": 10})
            self.assertEqual(second.usage, {"total_tokens": 2})
            self.assertEqual(client.usage["total_tokens"], 12)

    def test_output_cap_is_never_raised_to_a_provider_minimum(self):
        from yawn_inference import request_params

        for responses, field in ((True, "max_output_tokens"), (False, "max_tokens")):
            params = request_params(
                "m", Request((), max_tokens=3), responses=responses, stream=False
            )
            self.assertEqual(params[field], 3)
        for invalid in (True, 0, -1):
            with self.assertRaisesRegex(InferenceError, "bad_request"):
                Request((), max_tokens=invalid)

    async def test_client_guard_uses_owner_and_rechecks_after_retry(self):
        from unittest.mock import patch

        owner = asyncio.current_task()
        send = AsyncMock(side_effect=InferenceError("server"))

        async def current():
            self.assertIs(asyncio.current_task(), owner)
            return not send.await_count

        async with Client(
            {"default": Route("m", "https://example.invalid", "k")},
            transport=OfflineTransport(send),
            retries=1,
        ) as client:
            with (
                patch("yawn_inference.client.asyncio.sleep", new_callable=AsyncMock),
                self.assertRaisesRegex(InferenceError, "revoked"),
            ):
                await client.complete(Request((), current=current))
        send.assert_awaited_once()

    async def test_named_choice_rejects_other_calls_even_after_fallback(self):
        from types import SimpleNamespace as NS

        tools = tuple(
            {"type": "function", "function": {"name": name}}
            for name in ("finish", "write")
        )
        request = Request((), tools, tool_choice=tools[0])
        call = NS(id="w", function=NS(name="write", arguments="{}"))
        choice = NS(message=NS(tool_calls=[call]), finish_reason="tool_calls")
        raw = NS(choices=[choice], usage={"total_tokens": 8})
        create = AsyncMock(side_effect=[Exception("unsupported tool_choice"), raw])
        endpoint = Endpoint(NS(chat=NS(completions=NS(create=create))), "m", 1)
        with (
            self.assertWarnsRegex(UserWarning, "tool_choice"),
            self.assertRaisesRegex(InferenceError, "invalid_tool_calls"),
        ):
            await endpoint.complete(request)
        self.assertEqual(endpoint.usage, raw.usage)
        assert create.await_args is not None
        self.assertEqual(create.await_args.kwargs["tools"], [tools[0]])
        reply = Completion(calls=(Invocation("w", "write", "{}"),), usage=raw.usage)
        async with Client(
            {"default": Route("m", "https://example.invalid", "k")},
            transport=OfflineTransport(AsyncMock(return_value=reply)),
        ) as client:
            with self.assertRaisesRegex(InferenceError, "invalid_tool_calls"):
                await client.complete(request)
            self.assertEqual(client.usage, raw.usage)

    async def test_custom_transport_cannot_bypass_disabled_tools(self):
        reply = Completion(
            calls=(Invocation("id", "write", "{}"),),
            finish="tool_calls",
            usage={"total_tokens": 4},
        )
        send = AsyncMock(return_value=reply)
        async with Client(
            {"default": Route("m", "https://example.invalid", "k")},
            transport=OfflineTransport(send),
            retries=1,
        ) as client:
            tools = ({"type": "function", "function": {"name": "write"}},)
            for request in (Request(()), Request((), tools, tool_choice="none")):
                with self.assertRaisesRegex(InferenceError, "invalid_tool_calls"):
                    await client.complete(request)
            self.assertEqual(client.usage["total_tokens"], 8)
            self.assertEqual(send.await_count, 2)

    async def test_close_during_backoff_prevents_new_connections(self):
        from unittest.mock import patch

        for stream in (True, False):
            client = Client(
                {"default": Route("m", "https://example.invalid", "k")}, retries=1
            )

            async def close(delay, owner=client):
                await owner.close()

            with (
                patch.object(client, "_client", return_value=None) as connect,
                patch("yawn_inference.client.asyncio.sleep", close),
                patch(
                    "yawn_inference.transport.request_completion",
                    side_effect=InferenceError("connection"),
                ),
                self.assertRaisesRegex(InferenceError, "closed"),
            ):
                if stream:
                    await anext(client.stream(Request(())))
                else:
                    await client.complete(Request(()))
            connect.assert_called_once()

    async def test_decision_keeps_usage_and_disables_unchecked_retries(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        response = SimpleNamespace(
            answers=[SimpleNamespace(name="ok", type="refusal")],
            usage={"input_tokens": 8, "output_tokens": 0},
        )
        create = AsyncMock(return_value=response)
        single = SimpleNamespace(decisions=SimpleNamespace(create=create))
        client = SimpleNamespace(max_retries=2, with_options=Mock(return_value=single))
        questions = [{"name": "ok", "type": "predicate", "instructions": "OK?"}]
        for explicit, guarded, counted in (
            (False, True, False),
            (True, False, False),
            (False, False, True),
        ):
            client.with_options.reset_mock()
            endpoint = Endpoint(client, "m", 1, disable_retries=explicit)
            guard = AsyncMock(return_value=True) if guarded else None
            attempt = Mock() if counted else None
            request = Request(
                ({"role": "user", "content": "ok"},), current=guard, on_attempt=attempt
            )
            self.assertIsNone(await endpoint.decide(request, questions))
            if attempt:
                attempt.assert_called_once_with()
            client.with_options.assert_called_with(max_retries=0)
            self.assertEqual(client.max_retries, 2)
            self.assertEqual(endpoint.usage["total_tokens"], 8)
            params, observed = endpoint.observation()
            self.assertEqual(observed.answers, response.answers)
            assert create.await_args is not None
            self.assertEqual(params, create.await_args.kwargs)
            self.assertNotIn("current", params)

    async def test_access_deadline_stays_in_callers_task(self):
        from types import SimpleNamespace

        caller = asyncio.current_task()
        send = AsyncMock()

        async def slow_check():
            self.assertIs(asyncio.current_task(), caller)
            await asyncio.sleep(1)
            self.fail("check outlived the deadline")

        client = SimpleNamespace(decisions=SimpleNamespace(create=send))
        endpoint = Endpoint(client, "m", 0.02, current=slow_check)
        with self.assertRaises(asyncio.TimeoutError):
            await endpoint.decide(Request(()), [{"type": "predicate", "name": "ok"}])
        send.assert_not_called()

    async def test_unsolicited_call_is_not_a_text_completion(self):
        from types import SimpleNamespace

        call = SimpleNamespace(
            id="c", function=SimpleNamespace(name="write", arguments="{}")
        )
        msg = SimpleNamespace(tool_calls=[call], content="unexpected")
        choice = SimpleNamespace(message=msg, finish_reason="tool_calls")
        send = AsyncMock(
            return_value=SimpleNamespace(choices=[choice], usage={"total_tokens": 7})
        )
        sdk = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=send))
        )
        endpoint = Endpoint(sdk, "m", 1)
        for request in (
            Request(()),
            Request((), ({"type": "function"},), tool_choice="none"),
        ):
            with self.assertRaisesRegex(InferenceError, "invalid_tool_calls"):
                await endpoint.complete(request)
            self.assertIsNone(endpoint.result)
            self.assertEqual(endpoint.usage, {"total_tokens": 7})

    def test_retry_respects_classified_errors_without_a_host_property(self):
        from types import SimpleNamespace

        from yawn_inference.retry import should_retry

        for kind in ("revoked", "auth", "quota", "invalid_tool_calls"):
            self.assertFalse(
                should_retry(SimpleNamespace(outcome="error", error_kind=kind))
            )
        self.assertTrue(
            should_retry(SimpleNamespace(outcome="error", error_kind="server"))
        )

    def test_reject_ambiguous_calls_in_complete_responses(self):
        from types import SimpleNamespace

        fn = SimpleNamespace(name="lookup", arguments="{}")
        call = SimpleNamespace(id="id1", function=fn)
        for batch in ([], [call, call], [SimpleNamespace(id="", function=fn)]):
            with self.assertRaisesRegex(InferenceError, "invalid_tool_calls"):
                message_result(SimpleNamespace(tool_calls=batch), "tool_calls")

    async def test_choice_fallback_rechecks_permission_and_preserves_input(self):
        from types import SimpleNamespace

        tools = tuple(
            {"type": "function", "function": {"name": name}}
            for name in ("read", "finish")
        )
        request = Request((), tools, tool_choice=tools[1])
        choice = SimpleNamespace(
            message=SimpleNamespace(content="ok"), finish_reason="stop"
        )
        success = SimpleNamespace(choices=[choice], usage={"total_tokens": 9})
        for allowed in (True, False):
            create = AsyncMock(
                side_effect=[Exception("unsupported tool_choice"), success]
            )
            client = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=create))
            )
            gate = AsyncMock(side_effect=[True, allowed])
            endpoint = Endpoint(client, "example", 1, current=gate)
            if allowed:
                with self.assertWarnsRegex(UserWarning, "tool_choice"):
                    reply = await endpoint.complete(request)
                self.assertEqual(reply.usage, {"total_tokens": 9})
                assert create.await_args is not None
                self.assertEqual(create.await_args.kwargs["tools"], list(tools[1:]))
                self.assertNotIn("tool_choice", endpoint.params)
            else:
                with (
                    self.assertWarnsRegex(UserWarning, "tool_choice"),
                    self.assertRaisesRegex(InferenceError, "revoked"),
                ):
                    await endpoint.complete(request)
                create.assert_awaited_once()
            self.assertEqual(gate.await_count, 2)
            self.assertEqual(request.tools, tools)

    async def test_choice_cache_is_scoped_to_connection_model_and_protocol(self):
        from types import SimpleNamespace

        from yawn_inference import ClientPool

        pool = ClientPool()
        choice = SimpleNamespace(
            message=SimpleNamespace(content="ok"), finish_reason="stop"
        )
        send = AsyncMock(
            side_effect=[
                Exception("unsupported tool_choice"),
                SimpleNamespace(choices=[choice]),
            ]
        )
        sdk = SimpleNamespace(
            api_key="one",
            chat=SimpleNamespace(completions=SimpleNamespace(create=send)),
        )
        request = Request((), ({"type": "function"},), tool_choice="none")
        with self.assertWarnsRegex(UserWarning, "tool_choice"):
            await Endpoint(sdk, "m", 1, pool=pool).complete(request)
        self.assertTrue(Endpoint(sdk, "m", 1, pool=pool).without_choice)
        self.assertFalse(Endpoint(sdk, "m2", 1, pool=pool).without_choice)
        self.assertFalse(
            Endpoint(sdk, "m", 1, pool=pool, responses=True).without_choice
        )
        sdk.api_key = "two"
        self.assertFalse(Endpoint(sdk, "m", 1, pool=pool).without_choice)
        await pool.close()
        self.assertFalse(pool.unsupported_choices)

    async def test_guarded_stream_disables_sdk_retries_and_rechecks_fallback(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        send = AsyncMock(side_effect=Exception("unsupported tool_choice"))
        guarded = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=send))
        )
        client = SimpleNamespace(max_retries=2, with_options=Mock(return_value=guarded))
        endpoint = Endpoint(client, "m", 2)
        request = Request(
            (),
            ({"type": "function", "function": {"name": "f"}},),
            tool_choice="auto",
            current=AsyncMock(side_effect=[True, False]),
        )
        with (
            self.assertWarnsRegex(UserWarning, "tool_choice"),
            self.assertRaisesRegex(InferenceError, "revoked"),
        ):
            await anext(endpoint.stream(request))
        client.with_options.assert_called_once_with(max_retries=0)
        send.assert_awaited_once()
        assert send.await_args is not None
        self.assertNotIn("current", send.await_args.kwargs)
        self.assertEqual(client.max_retries, 2)

    async def test_rejected_batch_preserves_usage(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        choice = SimpleNamespace(
            message=SimpleNamespace(tool_calls=[None]), finish_reason="length"
        )
        response = SimpleNamespace(choices=[choice], usage={"total_tokens": 7})
        client = Client({"default": Route("m", "https://example.invalid", "k")})
        with (
            patch.object(client, "_client", return_value=None),
            patch(
                "yawn_inference.transport.request_completion",
                AsyncMock(return_value=response),
            ),
            self.assertRaisesRegex(InferenceError, "invalid_tool_calls"),
        ):
            await client.complete(Request(()))
        self.assertEqual(client.usage["total_tokens"], 7)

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
            async def complete(self, route, request, timeout) -> Completion:
                started.set()
                await asyncio.Event().wait()
                raise AssertionError("Expected cancellation")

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
