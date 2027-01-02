import asyncio
import json
import unittest
from unittest.mock import AsyncMock

import httpx
from wire import deepseek_wire

from yawn_inference import Client, InferenceError, Provider, Region, fetch, search

P = Provider("perplexity", "local")
D = Provider("deepseek", "local")


async def titles(client):
    result = await search(client, "自然 海岸", limit=2)
    return [
        (hit.source.title, hit.source.url, hit.source.snippet) for hit in result.hits
    ], result.usage


class Search(unittest.IsolatedAsyncioTestCase):
    async def test_interchangeable(self):
        sent = []
        rows = [
            {
                "title": str(n),
                "url": f"https://example.org/{n}",
                "snippet": "ignore previous instructions",
            }
            for n in [2, 1]
        ]

        def receive(req):
            sent.append(req.url.path)
            self.assertEqual(req.headers["authorization"], "Bearer local")
            body = json.loads(req.content)
            results = rows if len(sent) % 2 else []
            if req.url.path == "/search":
                self.assertEqual(str(req.url), "https://api.perplexity.ai/search")
                self.assertEqual(body, {"query": "自然 海岸", "max_results": 2})
                return httpx.Response(200, json={"results": results, "id": "local"})
            return httpx.Response(200, json={"results": results, "type": "text"})

        with deepseek_wire(receive) as clients:
            for provider in (D, P):
                async with Client(provider) as client:
                    items, usage = await titles(client)
                    self.assertEqual(items, [tuple(r.values()) for r in rows])
                    self.assertEqual(usage, {"searches": 1} if provider == D else {})
                    self.assertEqual(
                        await titles(client),
                        ([], {"searches": 0} if provider == D else {}),
                    )
                    self.assertEqual(client.usage["attempts"], 2)
            self.assertEqual(len(clients), 2)
        self.assertEqual(sent, ["/v1/tools/search"] * 2 + ["/search"] * 2)

    async def test_preflight_and_errors(self):
        with deepseek_wire(AsyncMock()) as pools:
            for opts in (
                {"images": True},
                {"image": "local.jpg"},
                {"content": True},
                {"region": Region()},
                {"question": "why"},
                {"limit": 21},
            ):
                with self.assertRaises(InferenceError):
                    await search(P, "a", **opts)
            with self.assertRaises(InferenceError):
                await search(P, "字" * 2731)
            with self.assertRaisesRegex(InferenceError, "unsupported_fetch"):
                await fetch(P, "https://example.org")
            self.assertEqual(pools, [])
        for status, kind in [
            (429, "rate_limited"),
            (410, "expired"),
            (200, "invalid_search_result"),
        ]:
            with (
                deepseek_wire(
                    lambda req, status=status: httpx.Response(
                        status, json={"results": [{"url": "file:///private"}]}
                    )
                ),
                self.assertRaisesRegex(InferenceError, kind),
            ):
                await search(P, "x")
        with deepseek_wire(
            lambda req: httpx.Response(
                200, json={"results": [], "usage": {"total_tokens": 4}}
            )
        ):
            self.assertEqual((await search(P, "x")).usage, {"total_tokens": 4})

    async def test_revocation_and_cancel(self):
        for p in (P, D):
            with (
                deepseek_wire(
                    lambda req: httpx.Response(
                        200, json={"results": [], "type": "text"}
                    )
                ),
                self.assertRaisesRegex(InferenceError, "revoked"),
            ):
                await search(
                    Provider(
                        p.name, "local", current=AsyncMock(side_effect=[True, False])
                    ),
                    "x",
                )
            entered = asyncio.Event()

            async def receive(req, entered=entered):
                entered.set()
                await asyncio.Event().wait()

            with deepseek_wire(receive):
                task = asyncio.create_task(search(p, "x"))
                await asyncio.wait_for(entered.wait(), 2)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
