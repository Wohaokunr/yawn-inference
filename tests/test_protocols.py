"""Public semantic callbacks, with no SDK or adapter test doubles."""

import asyncio
import unittest
from dataclasses import replace

from yawn_inference import (
    Client,
    Completion,
    Delta,
    InferenceError,
    Invocation,
    Media,
    ModelCapabilities,
    Prompt,
    Provider,
    Question,
    Request,
    Route,
    Text,
    Tool,
    Turn,
    collect_stream,
    complete,
)

READ = Tool("read", "Look up one value", {"type": "object"})
ADD = Tool("add", "Add two values", {"type": "object"})
CAPS = ModelCapabilities(functions="enabled", max_output_tokens=20, image_input=True)
QUERY = Request((Turn("user", "look up"),), (READ, ADD))


class Protocols(unittest.IsolatedAsyncioTestCase):
    async def test_one_operation_and_mixed_bindings(self):
        seen = []

        async def upper(prompt: Prompt) -> Completion:
            self.assertIsNone(prompt.http)
            seen.append(prompt)
            return Completion(prompt.turns[-1].text.upper())

        class Legacy:
            async def complete(self, route, request, timeout):
                return Completion(request.messages[-1]["content"].lower())

        local = Provider("upper-v1", complete=upper).route("letters")
        self.assertIsNone(local.api)
        self.assertIsNone(local.capabilities.protocol)
        self.assertEqual((await complete(local, "Hi")).text, "HI")
        native = Route("legacy", "https://example.invalid", "synthetic")
        async with Client({"default": native, "local": local}, transport=Legacy()) as c:
            self.assertEqual((await c.complete("Hi")).text, "hi")
            self.assertEqual((await c.complete("Hi", route="local")).text, "HI")
            with self.assertRaisesRegex(InferenceError, "unsupported_stream"):
                await anext(c.stream("?", route="local"))
            with self.assertRaisesRegex(InferenceError, "unsupported_decisions"):
                await c.decide("?", questions=[Question("x", "x?")], route="local")
            with self.assertRaisesRegex(InferenceError, "unsupported_function_mode"):
                await c.complete(QUERY, route="local")
        self.assertEqual(len(seen), 2)

    async def test_scoped_state_and_legacy_input(self):
        state = object()
        original = {"role": "user", "content": "look up"}
        calls = (Invocation("1", "read", "{}"),)
        sent = []

        async def read(prompt: Prompt) -> Completion:
            sent.append(prompt)
            if len(prompt.turns) == 1:
                return Completion("a", calls, "tool_calls", continuation=state)
            turn = prompt.turns[1]
            self.assertIs(turn.continuation, state)
            self.assertEqual(turn.parts, (Text("a"), *calls))
            return Completion(prompt.turns[-1].text)

        p = Provider("read-v1", complete=read, generation=CAPS)
        route = p.route("catalog")
        request = Request(
            (original,),
            ({"type": "function", "function": {"name": "read", "parameters": {}}},),
            owner="one",
        )
        first = await complete(route, request)
        self.assertEqual(sent[0].turns[0], QUERY.messages[0])
        self.assertEqual(sent[0].tools[0].name, "read")
        self.assertEqual(original, {"role": "user", "content": "look up"})
        follow = replace(
            request,
            messages=(*request.messages, first.turn(), Turn("tool", "five", "1")),
        )
        self.assertEqual((await complete(route, follow)).text, "five")
        for other, data in (
            (replace(p, name="read-v2").route("catalog"), follow),
            (replace(route, model="different"), follow),
            (route, replace(follow, owner="two")),
            (
                route,
                replace(
                    follow,
                    messages=(
                        replace(
                            first.turn(), content=(Invocation("1", "read", '{"n":42}'),)
                        ),
                        Turn("tool", "five", "1"),
                    ),
                ),
            ),
            (route, replace(follow, tools=(ADD,))),
            (replace(route, limits=ModelCapabilities(max_output_tokens=8)), follow),
        ):
            with self.assertRaisesRegex(InferenceError, "wrong_continuation"):
                await complete(other, data)
        self.assertEqual(len(sent), 2)

    async def test_preflight_and_ordered_media(self):
        dispatched = []
        turns = (
            Turn("developer", "caption"),
            Turn("user", (Text("left"), Media("image", b"png", "png"), Text("right"))),
        )

        async def describe(prompt):
            self.assertEqual(prompt.turns, turns)
            self.assertEqual(prompt.max_tokens, 7)
            return Completion(prompt.turns[1].text)

        route = Provider(
            "describe", complete=describe, generation=CAPS, owner="owner"
        ).route(
            "one",
            modalities=frozenset({"image", "text"}),
            limits=ModelCapabilities(max_output_tokens=7),
        )
        req = Request(turns, owner="owner", on_attempt=lambda: dispatched.append(1))
        self.assertEqual((await complete(route, req)).text, "leftright")
        for change, kind in (
            ({"max_tokens": 8}, "output_limit"),
            ({"owner": "two"}, "wrong_owner"),
            ({"strict_output": True, "output_schema": {}}, "unsupported_format"),
            ({"extra_body": {"private": 1}}, "unsupported_native_options"),
            ({"thinking": "enabled"}, "unsupported_native_options"),
            (
                {"response_format": {"type": "json_object"}},
                "unsupported_native_options",
            ),
        ):
            with self.assertRaisesRegex(InferenceError, kind):
                await complete(route, replace(req, **change))
        self.assertEqual(dispatched, [1])

    async def test_legacy_choice_and_required_arguments_at_the_boundary(self):
        seen = []

        async def respond(prompt):
            seen.append(prompt.tool_choice)
            return Completion(
                calls=(Invocation("one", "read", ""),), finish="tool_calls"
            )

        route = Provider("files", complete=respond, generation=CAPS).route("m")
        params = {
            "type": "object",
            "properties": {"n": {"type": "integer"}},
            "required": ["n"],
        }
        tool = {"type": "function", "function": {"name": "read", "parameters": params}}
        choice = {"type": "function", "function": {"name": "read"}}
        request = Request((), (tool,), tool_choice=choice)
        with self.assertRaisesRegex(InferenceError, "unsupported_tool"):
            await complete(
                route, replace(request, tool_choice={**choice, "native": True})
            )
        self.assertEqual(seen, [])
        with self.assertRaisesRegex(InferenceError, "invalid_tool_calls"):
            await complete(route, request)
        self.assertEqual(seen, [Tool("read", "", params)])

    async def test_interleaved_and_measured(self):
        async def stream(prompt):
            yield Delta(index=0, call_id="a", name="r", arguments="{")
            yield Delta(index=1, call_id="b", name="add", arguments="{")
            yield Delta(index=0, name="ead", arguments="}")
            yield Delta(usage={"total_tokens": 2})
            yield Delta(
                index=1, arguments="}", usage={"total_tokens": 1}, incremental=True
            )
            yield Delta(finish="tool_calls", continuation=prompt.model)
            yield Delta(usage={"total_tokens": 3})

        route = Provider("stream", stream=stream, generation=CAPS).route("m")
        async with Client(route) as client:
            with self.assertRaisesRegex(InferenceError, "unsupported_generation"):
                await client.complete(QUERY)
            reply = await collect_stream(client.stream(QUERY))
            self.assertEqual(
                reply.calls,
                (Invocation("a", "read", "{}"), Invocation("b", "add", "{}")),
            )
            self.assertEqual(reply.usage, {"total_tokens": 3})
            self.assertEqual(client.usage, reply.usage)
            with self.assertRaisesRegex(InferenceError, "invalid_tool_calls") as error:
                await collect_stream(client.stream(replace(QUERY, tool_choice=READ)))
            self.assertEqual(error.exception.usage, {"total_tokens": 3})
            self.assertEqual(client.usage, {"total_tokens": 6})

    async def test_no_executable_partial_results(self):
        base = Delta(index=0, call_id="a", name="read", arguments="{")
        for tail, error in (
            ((), "stream_interrupted"),
            ((Delta(finish="tool_calls"),), "invalid_tool_calls"),
            ((Delta(index=0, call_id="b", arguments="}"),), "invalid_tool_calls"),
            (
                (
                    Delta(index=0, arguments="}"),
                    Delta(finish="stop"),
                    Delta(text="late"),
                ),
                "stream_after_finish",
            ),
            ((Delta(finish="length"),), None),
            ((Delta(finish="content_filter"),), None),
        ):

            async def stream(prompt, tail=tail):
                yield base
                for item in tail:
                    yield item

            route = Provider("fragments", stream=stream, generation=CAPS).route("m")
            async with Client(route) as client:
                if error:
                    with self.assertRaisesRegex(InferenceError, error):
                        await collect_stream(client.stream(QUERY))
                else:
                    reply = await collect_stream(client.stream(QUERY))
                    self.assertFalse(reply.calls)
                    self.assertIsNone(reply.continuation)

    async def test_failure_after_terminal_and_budget_do_not_replay(self):
        starts = []

        async def stream(prompt):
            starts.append(prompt.max_tokens)
            yield Delta(index=0, call_id="r", name="read", arguments="{}")
            yield Delta(finish="tool_calls", usage={"total_tokens": 3})
            raise InferenceError("connection", usage={"total_tokens": 3})

        async def fail(prompt):
            starts.append(prompt.max_tokens)
            raise InferenceError("server", usage={"total_tokens": 5})

        route = Provider(
            "effects", complete=fail, stream=stream, generation=CAPS
        ).route("m")
        async with Client(route, retries=2) as c:
            events = []
            with self.assertRaisesRegex(InferenceError, "connection"):
                async for part in c.stream(QUERY):
                    events.append(part)
            self.assertFalse(any(e.finish for e in events))
            with self.assertRaisesRegex(InferenceError, "budget"):
                await c.complete(replace(QUERY, token_budget=5))
            with self.assertRaisesRegex(InferenceError, "server"):
                await c.complete(replace(QUERY, retryable=False))
            self.assertEqual(starts, [20, 5, 20])
            self.assertEqual(c.usage, {"total_tokens": 13})

    async def test_backpressure_close_and_inflight_revocation(self):
        events = []
        allowed = True

        async def current():
            return allowed

        async def stream(prompt):
            nonlocal allowed
            try:
                yield Delta(text="first")
                events.append("read")
                allowed = False
                yield Delta(text="restricted", usage={"total_tokens": 4})
            finally:
                await asyncio.sleep(0)
                events.append("closed")

        route = Provider("guard", current=current, stream=stream).route("m")
        async with Client(route) as client:
            it = client.stream("a")
            self.assertEqual((await anext(it)).text, "first")
            self.assertEqual(events, [])
            await it.aclose()
            self.assertEqual(events, ["closed"])
            with self.assertRaisesRegex(InferenceError, "revoked") as error:
                await collect_stream(client.stream("b"))
            self.assertEqual(error.exception.usage, {"total_tokens": 4})
            self.assertEqual(client.usage, error.exception.usage)
            self.assertEqual(events, ["closed", "read", "closed"])
        await client.close()

    async def test_owned_http_isolation_and_borrowed_transport(self):
        import httpx

        opened = []

        async def inspect(prompt):
            http = prompt.http
            opened.append(http)
            self.assertNotIn("authorization", http.headers)
            return Completion(http.headers["x-lab"])

        service = Provider(
            "catalog-v2",
            "first",
            base_url="http://127.0.0.1",
            auth_header="X-Lab",
            complete=inspect,
        )
        routes = {
            name: replace(service, key=name).route("same") for name in ("one", "two")
        }
        async with Client(routes) as client:
            answers = await asyncio.gather(
                *(client.complete("read", route=k) for k in ("one", "two", "one"))
            )
            self.assertEqual([r.text for r in answers], ["one", "two", "one"])
            self.assertIs(opened[0], opened[2])
            self.assertIsNot(opened[0], opened[1])
            self.assertFalse(any(h.is_closed for h in opened))
        self.assertTrue(all(h.is_closed for h in opened))

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, text=req.url.path)
            )
        ) as existing:

            async def borrow(prompt):
                response = await existing.get("https://example.invalid/" + prompt.model)
                return Completion(response.text)

            self.assertEqual(
                (
                    await complete(
                        Provider("borrow", complete=borrow).route("test"), "go"
                    )
                ).text,
                "/test",
            )
            self.assertFalse(existing.is_closed)

    async def test_cancel_and_timeout_keep_latest_charge(self):
        ready = asyncio.Event()
        closed = []

        async def stream(prompt):
            try:
                yield Delta(usage={"total_tokens": 2})
                ready.set()
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                closed.append(prompt.model)

        route = Provider("slow", stream=stream).route("test")
        async with Client(route, timeout=0.05, retries=2) as client:
            pending = asyncio.create_task(collect_stream(client.stream("cancel")))
            await ready.wait()
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
            with self.assertRaisesRegex(InferenceError, "timeout") as error:
                await collect_stream(client.stream("timeout"))
            self.assertEqual(error.exception.usage, {"total_tokens": 2})
            self.assertEqual(client.usage, {"total_tokens": 4})
            self.assertEqual(closed, ["test", "test"])

    async def test_terminal_account_and_async_cleanup(self):
        clean = []

        async def wait(prompt):
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                clean.append("finished")

        async def stream(prompt):
            yield Delta(usage={"prompt_tokens": 2})
            yield Delta(text="ok", usage={"completion_tokens": 1})
            yield Delta(finish="stop")

        p = Provider("count", complete=wait, stream=stream)
        route = p.route("model")
        self.assertNotEqual(
            route.recovery_key, replace(p, complete=None).route("model").recovery_key
        )
        async with Client(route, timeout=0.05) as client:
            result = await collect_stream(client.stream("count"))
            self.assertEqual(result.usage["total_tokens"], 3)
            self.assertEqual(result.usage, client.usage)
            with self.assertRaisesRegex(InferenceError, "timeout"):
                await client.complete("wait")
            self.assertEqual(clean, ["finished"])

    async def test_retry_uses_the_same_known_cost_with_or_without_streaming(self):
        offers = []
        initial = {"prompt_tokens": 1, "completion_tokens": 1}

        def charge(prompt):
            offers.append(prompt.max_tokens)
            if len(offers) == 1:
                raise InferenceError("server", usage=initial)

        async def generate(prompt):
            charge(prompt)
            return Completion("paid", usage={"total_tokens": 3})

        async def stream(prompt):
            charge(prompt)
            yield Delta(text="paid", usage={"total_tokens": 3}, finish="stop")

        route = Provider("meter", complete=generate, stream=stream).route("m")
        request = Request((), token_budget=9, input_reserve=1)
        for live in (False, True):
            offers.clear()
            async with Client(route, retries=1) as c:
                result = await (
                    collect_stream(c.stream(request)) if live else c.complete(request)
                )
                self.assertEqual(offers, [8, 6])
                self.assertEqual(result.usage, {"total_tokens": 5})
                self.assertEqual(c.usage, {**initial, "total_tokens": 5})

    async def test_stream_preserves_known_charge_and_aliases(self):
        counts = {"input_tokens": 1, "output_tokens": 2}

        async def stream(prompt):
            yield Delta(usage=counts)
            yield Delta(finish="stop", usage={"total_tokens": 0})

        expected = Completion(usage=counts).usage
        async with Client(Provider("meter", stream=stream).route("m")) as c:
            with self.assertRaisesRegex(InferenceError, "invalid_usage") as error:
                await collect_stream(c.stream("read"))
            self.assertEqual(error.exception.usage, expected)
            self.assertEqual(c.usage, expected)
        self.assertEqual(counts, {"input_tokens": 1, "output_tokens": 2})
