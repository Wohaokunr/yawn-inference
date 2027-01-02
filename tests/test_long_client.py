"""Public short calls and a reusable service against the same SDK HTTP peer."""

import asyncio
import json
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, patch

from wire import http_server, message, response

from yawn_inference import (
    Client,
    Completion,
    InferenceError,
    ModelCapabilities,
    Provider,
    Question,
    Request,
    collect_stream,
    complete,
    decide,
    fetch,
    new_client,
    ocr,
    search,
)
from yawn_inference.clients import new_http


class LongClient(unittest.IsolatedAsyncioTestCase):
    async def test_one_service_uses_one_pool_per_transport(self):
        calls, sdks, direct = [], [], []

        def make(*args, **kw):
            sdk = new_client(*args, **kw)
            sdks.append(sdk)
            sdk.close = AsyncMock(wraps=sdk.close)
            return sdk

        def http(*args, **kw):
            transport = new_http(*args, **kw)
            direct.append(transport)
            transport.aclose = AsyncMock(wraps=transport.aclose)
            return transport

        async def peer(method, path, headers, raw):
            body = json.loads(raw) if raw.startswith(b"{") else {}
            calls.append((method, path, headers["authorization"], body))
            if path == "/v1/tools/search":
                return 200, {
                    "type": "text",
                    "results": [{"url": "https://example.org", "title": body["query"]}],
                }
            if path == "/v1/tools/fetch":
                return 200, {"content": body["url"]}
            if "ocr" in path:
                return 200, {
                    "id": "scan",
                    "purpose": "text_recognition",
                    "page_count": 1,
                    "pages": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
                }
            if path == "/decisions":
                return 200, {
                    "answers": [
                        {"name": "ok", "type": "predicate", "probability": 0.8}
                    ],
                    "usage": {"total_tokens": 2},
                }
            if body["input"][0]["content"] == "bad":
                return 400, {"error": {"message": "bad"}}
            answer = response(message("ok"), usage={"total_tokens": 3})
            if body["stream"]:
                return (
                    200,
                    b'data: {"type":"response.output_text.delta","delta":"ok"}\n\ndata: '
                    + json.dumps(
                        {"type": "response.completed", "response": answer}
                    ).encode()
                    + b"\n\n",
                )
            return 200, answer

        async with http_server(peer) as (url, sockets):
            service = Provider(
                "lab",
                "local",
                base_url=url,
                generation=ModelCapabilities(protocol="openai"),
                decisions="openai",
                search="deepseek",
                fetch="deepseek",
                ocr="deepseek",
            )
            r = service.route("model-a", api="responses")
            q = [Question("ok", "ok?")]
            native = Request(({"role": "user", "content": "go"},))
            with (
                patch("yawn_inference.clients.new_client", make),
                patch("yawn_inference.clients.new_http", http),
            ):
                short = await complete(r, "go")
                verdict = await decide(r, "go", questions=q)
                with self.assertRaisesRegex(InferenceError, "bad_request"):
                    await complete(r, "bad")
                self.assertEqual(len(sdks), 3)
                for binding in ({"default": r}, r, service):
                    opts = {"route": r} if binding is service else {}
                    async with Client(binding, timeout=5) as client:
                        start = len(sockets)
                        self.assertEqual(await client.complete(native, **opts), short)
                        self.assertEqual(
                            await client.decide("go", questions=q, **opts), verdict
                        )
                        with self.assertRaisesRegex(InferenceError, "bad_request"):
                            await client.complete("bad", **opts)
                        self.assertEqual(calls[-3:], calls[:3])
                        streamed = await collect_stream(client.stream("go", **opts))
                        self.assertEqual(
                            (streamed.text, streamed.usage), ("ok", short.usage)
                        )
                        await client.complete("go", route=replace(r, model="model-b"))
                        self.assertEqual(calls[-1][3]["model"], "model-b")
                        self.assertEqual(len(sockets) - start, 1)
                        self.assertEqual(
                            (await search(client, "news")).hits[0].source.title, "news"
                        )
                        self.assertEqual(
                            (await fetch(client, "https://example.org")).text,
                            "https://example.org",
                        )
                        self.assertEqual(
                            (await ocr(client, b"doc", name="x.pdf")).pages[0].text,
                            "ok",
                        )
                        self.assertEqual(len(sockets) - start, 2)
                        self.assertEqual(
                            client.usage,
                            {
                                "total_tokens": 11,
                                "attempts": 3,
                                "searches": 1,
                                "fetches": 1,
                                "ocr_pages": 1,
                            },
                        )
                    await client.close()
                    with self.assertRaisesRegex(InferenceError, "closed"):
                        await client.complete("stop", **opts)
                    with self.assertRaisesRegex(InferenceError, "closed"):
                        await search(client, "stop")
            self.assertEqual((len(calls), len(sdks), len(direct)), (27, 6, 3))
            self.assertTrue(
                all(c[0] == "POST" and c[2] == "Bearer local" for c in calls)
            )
            for sdk in sdks:
                self.assertTrue(sdk.is_closed())
                sdk.close.assert_awaited_once()
            for transport in direct:
                self.assertTrue(transport.is_closed)
                transport.aclose.assert_awaited_once()

    async def test_explicit_identity_and_lazy_connections(self):
        p = Provider("deepseek", "local", owner="one")
        r = p.route("deepseek-flash")
        other = replace(p, owner="two").route(r.model)
        with (
            patch("yawn_inference.clients.new_client") as create,
            patch("yawn_inference.clients.new_http") as direct,
        ):
            async with Client(p) as c:
                with self.assertRaisesRegex(InferenceError, "no_route"):
                    await c.complete("hello")
                for foreign in (
                    other,
                    replace(p, key="different").route(r.model),
                    replace(p, proxy="http://127.0.0.1:321").route(r.model),
                    replace(p, current=AsyncMock(return_value=True)).route(r.model),
                    replace(p, base_url="https://other.invalid").route(r.model),
                ):
                    with self.assertRaisesRegex(InferenceError, "wrong_endpoint"):
                        await c.complete("hello", route=foreign)
            async with Client({"default": r, "two": other}) as c:
                with self.assertRaisesRegex(InferenceError, "expected_provider_client"):
                    await search(c, "hello")
            create.assert_not_called()
            direct.assert_not_called()

    async def test_concurrent_and_inflight_grant(self):
        send = AsyncMock(return_value=Completion("ok", usage={"total_tokens": 3}))

        class Offline:
            complete = send

        service = Provider("openai", "local")
        route = service.route("gpt-5.4", api="responses")
        grant = AsyncMock(side_effect=[True, False])
        async with Client(route, transport=Offline(), retries=1) as c:
            with self.assertRaisesRegex(InferenceError, "revoked") as denied:
                await c.complete(Request((), current=grant))
            self.assertEqual(denied.exception.usage, {"total_tokens": 3})
            self.assertEqual(c.usage, denied.exception.usage)
            send.assert_awaited_once()
        entered = asyncio.Event()

        async def peer(method, path, headers, body):
            entered.set()
            return 200, response(message("ok"))

        with patch("yawn_inference.clients.new_client", wraps=new_client) as make:
            async with http_server(peer) as (url, _):
                p = replace(service, base_url=url)
                async with Client(p) as c:
                    await asyncio.gather(
                        *(
                            c.complete("go", route=p.route(name, api="responses"))
                            for name in ("a", "b", "a")
                        )
                    )
                    self.assertTrue(entered.is_set())
                    make.assert_called_once()

    async def test_grant_timeout_after_dispatch_keeps_the_charge(self):
        allowed = True

        async def current():
            if not allowed:
                await asyncio.Event().wait()
            return True

        class Transport:
            async def complete(self, route, request, timeout):
                nonlocal allowed
                allowed = False
                return Completion("private", usage={"total_tokens": 7})

        r = Provider("openai", "local", current=current).route("gpt-5.4")
        async with Client(r, transport=Transport(), timeout=0.05, retries=1) as client:
            with self.assertRaisesRegex(InferenceError, "timeout") as caught:
                await client.complete(Request((), token_budget=8))
            self.assertEqual(caught.exception.usage, {"total_tokens": 7})
            self.assertEqual(client.usage, {"total_tokens": 7})

    async def test_close_starts_both_transports_and_joins_cancellation(self):
        started, release, sdk_closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def pause_close():
            started.set()
            await release.wait()
            await release_http()

        p = Provider("openai", "local")
        c = Client(p.route("gpt-5.4"))
        sdk = c._sdk()
        http = c._http()
        close, release_http = sdk.close, http.aclose

        async def track_close():
            await close()
            sdk_closed.set()

        with (
            patch.object(http, "aclose", side_effect=pause_close) as blocked,
            patch.object(sdk, "close", side_effect=track_close) as joined,
        ):
            closing = asyncio.create_task(c.close())
            try:
                await asyncio.wait_for(started.wait(), 1)
                await asyncio.wait_for(sdk_closed.wait(), 1)
                closing.cancel()
                await asyncio.sleep(0)
                self.assertFalse(closing.done())
            finally:
                release.set()
                await asyncio.gather(closing, return_exceptions=True)
            await c.close()
            blocked.assert_awaited_once()
            joined.assert_awaited_once()
        self.assertTrue(closing.cancelled())
        self.assertTrue(sdk.is_closed())
        self.assertTrue(http.is_closed)

    async def test_proxy_pool_owner_and_exception_cleanup(self):
        from yawn_inference import ClientPool

        pool = ClientPool()
        p = Provider("openai", "local", owner="A")

        def get(provider):
            return pool.get(
                provider.owner,
                provider.base_url,
                provider.key,
                proxy=provider.proxy,
                retry=False,
            )

        try:
            first = get(p)
            self.assertIs(first, get(p))
            sdks = [
                first,
                get(replace(p, owner="B")),
                get(replace(p, key="other")),
                get(replace(p, proxy="http://127.0.0.1:321")),
            ]
            self.assertEqual(len(set(sdks)), 4)
            self.assertTrue(all(sdk.max_retries == 0 for sdk in sdks))
        finally:
            await pool.close()
        self.assertTrue(all(sdk.is_closed() for sdk in sdks))
        with self.assertRaises(ZeroDivisionError):
            async with Client(p.route("gpt-5.4")) as c:
                sdk = c._sdk()
                self.assertIs(sdk, c._client("default", p.route("gpt-5.4")))
                raise ZeroDivisionError
        self.assertTrue(sdk.is_closed())
