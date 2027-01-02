import asyncio
import json
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock

import httpx2
from wire import LUNA, message, response, wire

from yawn_inference import (
    Client,
    InferenceError,
    ModelCapabilities,
    Provider,
    Request,
    complete,
    web_search,
)

GATE = Provider(
    "private",
    "local",
    base_url="https://gateway.invalid/v1",
    generation=ModelCapabilities(
        protocol="openai",
        json_schema=True,
        max_output_tokens=100,
        hosted=frozenset({"web_search"}),
    ),
)
STRICT = Request(
    ({"role": "user", "content": "test"},),
    output_schema={"type": "object", "properties": {}},
    strict_output=True,
)


class Binding(unittest.IsolatedAsyncioTestCase):
    async def test_real_schema_and_ceiling(self):
        sent = []

        def receive(req):
            sent.append((str(req.url), json.loads(req.content)))
            return httpx2.Response(200, json=response(message("{}")))

        route = GATE.route(
            "alias", api="responses", limits=ModelCapabilities(max_output_tokens=20)
        )
        self.assertEqual(route.capabilities.max_output_tokens, 20)
        self.assertIsNone(
            replace(LUNA, base_url=route.base_url).capabilities.json_schema
        )
        with wire(receive):
            for r, error, req in (
                (replace(LUNA, base_url=route.base_url), "unsupported_format", STRICT),
                (
                    replace(route, limits=ModelCapabilities(json_schema=False)),
                    "unsupported_format",
                    STRICT,
                ),
                (route, "output_limit", replace(STRICT, max_tokens=21)),
                (
                    replace(route, tools=False),
                    "unsupported_tools",
                    Request((), hosted=(web_search(),)),
                ),
                (
                    route,
                    "bad_request",
                    replace(STRICT, extra_body={"max_output_tokens": 21}),
                ),
            ):
                with self.assertRaisesRegex(InferenceError, error):
                    await complete(r, req)
            for r in (LUNA, route):
                self.assertEqual((await complete(r, STRICT)).text, "{}")
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[1][0], GATE.base_url + "/responses")
        self.assertTrue(sent[0][1]["text"]["format"]["strict"])
        self.assertEqual(sent[0][1]["text"], sent[1][1]["text"])

    async def test_same_ceiling_same_payload(self):
        sent = []

        def receive(req):
            sent.append(json.loads(req.content))
            return httpx2.Response(200, json=response(message("{}")))

        first = GATE.route("alias", api="responses")
        other = replace(first, limits=ModelCapabilities(max_output_tokens=100))
        self.assertEqual(first.recovery_key, other.recovery_key)
        with wire(receive):
            for route in (first, other):
                await complete(route, STRICT)
        self.assertEqual(sent[0], sent[1])
        self.assertEqual(sent[0]["max_output_tokens"], 100)

    async def test_concurrent_pool_and_revocation(self):
        allowed = True

        async def current():
            return allowed

        async def receive(req):
            nonlocal allowed
            await asyncio.sleep(0)
            if b"blocked" in req.content:
                allowed = False
            return httpx2.Response(
                200, json=response(message("ok"), usage={"total_tokens": 3})
            )

        r = replace(GATE, current=current, owner="tenant").route(
            "alias", api="responses"
        )
        with wire(receive) as pools:
            async with Client({"default": r}) as c:
                await asyncio.gather(c.complete(STRICT), c.complete(STRICT))
                self.assertEqual(len(pools), 1)
                with self.assertRaisesRegex(InferenceError, "wrong_owner"):
                    await c.complete(replace(STRICT, owner="other"))
                with self.assertRaisesRegex(InferenceError, "revoked"):
                    await c.complete(Request(({"role": "user", "content": "blocked"},)))
                self.assertEqual(c.usage["total_tokens"], 9)
        t = AsyncMock()
        async with Client({"default": r}, transport=t) as c:
            with self.assertRaisesRegex(InferenceError, "revoked"):
                await c.complete(STRICT)
        async with Client({"default": GATE.route("alias")}, transport=t) as c:
            with self.assertRaisesRegex(InferenceError, "output_limit"):
                await c.complete(Request((), max_tokens=101))
            with self.assertRaisesRegex(InferenceError, "bad_request"):
                await c.complete(Request((), extra_body={"max_tokens": 300}))
        t.complete.assert_not_called()
