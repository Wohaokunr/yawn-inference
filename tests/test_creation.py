import base64
import json
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock

import httpx2
from test_research import png
from wire import ASTRA, FLASH, LUNA, events, message, response, wire

from yawn_inference import (
    Artifact,
    Client,
    Discovery,
    FileRef,
    InferenceError,
    Knowledge,
    Provider,
    Request,
    StoreRef,
    StreamCollector,
    collect_stream,
    complete,
    embed,
    image,
    image_generation,
    temporary_store,
)

O = Provider("openai", "local", owner="team-a")
ENC = base64.b64encode(png()).decode()
INPUT = ({"role": "user", "content": "问"},)
FUNCTION = {
    "type": "function",
    "function": {
        "name": "find",
        "description": "find papers",
        "parameters": {"type": "object", "properties": {}},
    },
}
LOOKUP = {
    "type": "tool_search_call",
    "execution": "client",
    "status": "completed",
    "id": "tsc_1",
    "call_id": "call_1",
    "arguments": {"query": "find"},
}
INVOKE = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_2",
    "name": "find",
    "arguments": "{}",
    "status": "completed",
}


class ImageTests(unittest.IsolatedAsyncioTestCase):
    async def test_original_and_edit(self):
        sent = []

        def peer(req):
            sent.append(req)
            return httpx2.Response(
                200,
                json={
                    "created": 1,
                    "data": [{"b64_json": ENC, "encrypted_edit_state": "bound"}],
                    "output_format": "png",
                    "size": "12x12",
                    "usage": {"total_tokens": 12},
                },
            )

        with wire(peer) as clients:
            async with Client(O) as c:
                first = await image(c, "sunrise", quality="low")
                next_image = await image(c, "night", inputs=(first, png()))
                mask = await image(c, "moon", inputs=[next_image], mask=png(alpha=True))
                self.assertEqual(
                    c.usage, {"attempts": 3, "total_tokens": 36, "images": 3}
                )
                with self.assertRaisesRegex(InferenceError, "invalid_image_mask"):
                    await image(c, "night", inputs=[first], mask=png())
                for other in (
                    replace(O, owner="other"),
                    replace(O, key="other"),
                    replace(O, base_url="https://gateway.invalid/v1"),
                ):
                    with self.assertRaisesRegex(InferenceError, "wrong_owner"):
                        await image(other, "next", inputs=[first])
        self.assertEqual(len(clients), 1)
        self.assertEqual(
            (first.origin, next_image.origin, mask.origin),
            ("generated", "edited", "edited"),
        )
        self.assertNotEqual(first.id, next_image.id)
        self.assertEqual(sent[0].url.path, "/v1/images/generations")
        self.assertEqual(json.loads(sent[0].content)["model"], "gpt-image-2.6-flare")
        self.assertEqual(sent[1].url.path, "/v1/images/edits")
        self.assertEqual(sent[1].content.count(png()), 2)
        self.assertIn(b"bound", sent[1].content)
        self.assertIn(b'name="mask"', sent[2].content)
        self.assertNotIn(b"bound\r\n", sent[2].content)
        self.assertNotIn("bound", repr(first))

    async def test_previews_and_truncation(self):
        frame = {
            "type": "image_generation.partial_image",
            "partial_image_index": 0,
            "b64_json": ENC,
            "size": "12x12",
            "output_format": "png",
        }
        sink = AsyncMock()
        with (
            wire(lambda _: events(frame)),
            self.assertRaisesRegex(InferenceError, "incomplete_image"),
        ):
            await image(O, "x", on_preview=sink)
        preview = sink.await_args.args[0]
        self.assertEqual(preview.origin, "preview")
        with self.assertRaisesRegex(InferenceError, "expected_final_image"):
            await image(O, "x", inputs=[preview])
        with wire(
            lambda _: events(
                frame,
                {
                    **frame,
                    "type": "image_generation.completed",
                    "usage": {"total_tokens": 40},
                },
            )
        ):
            result = await image(O, "x", on_preview=sink)
        self.assertEqual(
            (result.data, result.usage), (png(), {"total_tokens": 40, "images": 1})
        )

    async def test_hosted_with_calls_and_preview(self):
        hosted = {
            "type": "image_generation_call",
            "id": "ig_1",
            "status": "completed",
            "action": "generate",
            "output_format": "png",
            "result": ENC,
        }
        done = response(hosted, INVOKE)
        with wire(lambda _: httpx2.Response(200, json=done)):
            result = await complete(
                ASTRA, Request(INPUT, tools=(FUNCTION,), hosted=(image_generation(),))
            )
        self.assertEqual(result.calls[0].name, "find")
        self.assertIsInstance(result.parts[1], Artifact)
        self.assertEqual(result.parts[1].call_id, "ig_1")
        self.assertNotIn(ENC, json.dumps(result.continuation.output))

        def peer(req):
            assert json.loads(req.content)["tools"][1]["partial_images"] == 2
            return events(
                {
                    "type": "response.image_generation_call.partial_image",
                    "item_id": "ig_1",
                    "partial_image_b64": ENC,
                },
                {"type": "response.completed", "response": done},
            )

        stream = StreamCollector()
        previews = []
        with wire(peer):
            async with Client({"default": ASTRA}) as c:
                async for delta in c.stream(
                    Request(
                        INPUT, tools=(FUNCTION,), hosted=(image_generation(previews=2),)
                    )
                ):
                    if delta.preview:
                        previews.append(delta.preview)
                    stream.feed(delta)
        self.assertEqual(stream.result().parts, result.parts)
        self.assertEqual(previews[0].origin, "preview")
        self.assertEqual(result.usage, {"images": 1})


class DiscoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_hosted_lookup_is_not_a_function(self):
        found = [
            {
                **LOOKUP,
                "execution": "server",
                "call_id": None,
                "arguments": {"paths": ["find"]},
            },
            {
                "type": "tool_search_output",
                "execution": "server",
                "id": "tso_1",
                "call_id": None,
                "status": "completed",
                "tools": [
                    {
                        "type": "function",
                        "name": "find",
                        "description": "not trusted",
                        "parameters": {},
                        "defer_loading": True,
                    }
                ],
            },
        ]
        sent = []

        def peer(req):
            sent.append(json.loads(req.content))
            return httpx2.Response(200, json=response(*found, INVOKE))

        request = Request(INPUT, tools=(FUNCTION,), tool_search="server")
        with wire(peer):
            result = await complete(LUNA, request)
            self.assertEqual(result.parts[0], Discovery("server", loaded=("find",)))
            self.assertTrue(sent[0]["tools"][0]["defer_loading"])
            self.assertEqual(sent[0]["tools"][1]["type"], "tool_search")
            self.assertNotIn("not trusted", repr(result.continuation.output))
            self.assertEqual(len(result.calls), 1)
            self.assertEqual(result.usage["tool_searches"], 1)
            found[1]["tools"][0]["name"] = "hidden"
            with self.assertRaisesRegex(InferenceError, "invalid_tool_search"):
                await complete(LUNA, request)
            with self.assertRaisesRegex(InferenceError, "unsupported_tool_search"):
                await complete(FLASH, request)

    async def test_client_lookup_and_replay(self):
        from yawn_inference import assistant_payload, web_search

        for route in (LUNA, FLASH):
            sent = []

            def peer(req, sent=sent):
                sent.append(json.loads(req.content))
                return httpx2.Response(
                    200, json=response(LOOKUP if len(sent) == 1 else INVOKE)
                )

            request = Request(INPUT, tools=(FUNCTION,), tool_search="client")
            with wire(peer):
                result = await complete(route, request)
                self.assertEqual(result.lookup.call_id, "call_1")
                self.assertFalse(result.calls)
                resolved = result.supply_tools(("find",))
                message = assistant_payload("", (), continuation=resolved.continuation)
                result = await complete(
                    route, replace(request, messages=(*INPUT, message))
                )
            self.assertEqual(result.calls[0].name, "find")
            self.assertEqual(sent[0]["tools"], sent[1]["tools"])
            self.assertNotIn("papers", json.dumps(sent[0]))
            self.assertEqual(
                sent[0].get("prompt_cache_key"), sent[1].get("prompt_cache_key")
            )
            self.assertEqual(sent[1]["input"][-1]["call_id"], "call_1")
            self.assertEqual(sent[1]["input"][-1]["tools"][0]["name"], "find")
            if route == FLASH:
                self.assertNotIn("id", sent[1]["input"][-2])
                self.assertNotIn("defer_loading", sent[1]["input"][-1]["tools"][0])
        with wire(lambda _: httpx2.Response(200, json=response(INVOKE))):
            with self.assertRaisesRegex(InferenceError, "tool_not_loaded"):
                await complete(LUNA, request)
            with self.assertRaisesRegex(InferenceError, "unsupported_tool_search"):
                await complete(
                    FLASH, replace(request, hosted=(web_search("deepseek_web_search"),))
                )


class KnowledgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_vector_order_missing_and_bad_values(self):
        vectors = [
            {"object": "embedding", "index": 1, "embedding": [0.0, 1.0]},
            {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
        ]
        calls = []

        def peer(req):
            body = json.loads(req.content)
            calls.append(body)
            return httpx2.Response(
                200,
                json={
                    "object": "list",
                    "model": body["model"],
                    "data": vectors,
                    "usage": {"prompt_tokens": 2, "total_tokens": 2},
                },
            )

        with wire(peer):
            batch = await embed(O, ["A", "B"], dimensions=2)
            self.assertEqual(batch.vectors, ((1.0, 0.0), (0.0, 1.0)))
            self.assertEqual(batch.purpose, "search")
            self.assertEqual(batch.usage["total_tokens"], 2)
            for bad in (
                {"index": 0},
                {"index": 2},
                {"embedding": [1.0]},
                {"embedding": ["x", 0.0]},
            ):
                vectors[0] = {
                    "object": "embedding",
                    "index": 1,
                    "embedding": [0.0, 1.0],
                    **bad,
                }
                with self.assertRaisesRegex(InferenceError, "invalid_embeddings"):
                    await embed(O, ["A", "B"], dimensions=2)
            vectors.pop(0)
            with self.assertRaisesRegex(InferenceError, "invalid_embeddings"):
                await embed(O, ["A", "B"], dimensions=2)
            self.assertEqual(
                (await embed(O, "single", dimensions=2)).vectors, ((1.0, 0.0),)
            )
        self.assertEqual(calls[-1]["input"], ["single"])

    async def test_isolated_collections_revocation_partial_index_and_cleanup(self):
        requests = []
        leak = False

        def peer(req):
            path = req.url.path
            body = json.loads(req.content) if req.content else {}
            requests.append((path, body))
            if path.endswith("/vector_stores"):
                return httpx2.Response(200, json={"id": "vs_A"})
            if req.method == "DELETE":
                return httpx2.Response(
                    200, json={"id": path.split("/")[-1], "deleted": True}
                )
            if path.endswith("/search"):
                name = "B" if "vs_B" in path or leak else "A"
                return httpx2.Response(
                    200,
                    json={
                        "object": "vector_store.search_results.page",
                        "data": [
                            {
                                "file_id": "file-" + name,
                                "filename": "Title " + name,
                                "score": 0.8,
                                "content": [{"type": "text", "text": "Text " + name}],
                            }
                        ],
                    },
                )
            sid = path.split("/")[3]
            fid = body.get("file_id") or path.split("/")[-1]
            status = (
                "failed"
                if fid.endswith("bad")
                else "in_progress"
                if body
                else "completed"
            )
            return httpx2.Response(
                200,
                json={
                    "id": fid,
                    "status": status,
                    "vector_store_id": sid,
                    "attributes": {
                        "yawn_file_id": fid,
                        "category": "paper" if fid == "file-A" else "memo",
                    },
                    "last_error": {"code": "unsupported_file"}
                    if status == "failed"
                    else None,
                },
            )

        a = FileRef("file-A", "openai", "team-a")
        b = FileRef("file-B", "openai", "team-b")
        with wire(peer):
            async with (
                Client(O) as ca,
                Client(replace(O, owner="team-b")) as cb,
                temporary_store(ca) as ka,
            ):
                kb = Knowledge(cb, StoreRef("vs_B", "team-b"))
                self.assertEqual(
                    (await ka.add(a, attributes={"category": "paper"})).status,
                    "in_progress",
                )
                with self.assertRaisesRegex(InferenceError, "no_indexed_files"):
                    await ka.search("query")
                failed = await ka.add(replace(a, id="file-bad"))
                self.assertEqual(failed.error, "unsupported_file")
                await ka.wait(a)
                await kb.status(b)
                with self.assertRaisesRegex(InferenceError, "wrong_owner"):
                    await ka.status(b)
                await ka.status(replace(a, id="file-other"))
                with self.assertRaisesRegex(InferenceError, "no_indexed_files"):
                    await ka.search("query", where={"category": "private"})
                result = await ka.search("query", limit=1, where={"category": "paper"})
                self.assertNotIn("file-other", json.dumps(requests[-1]))
                self.assertEqual(result.hits[0].content[0].text, "Text A")
                self.assertNotIn("file-B", json.dumps(requests[-1]))
                self.assertNotIn("bad", json.dumps(requests[-1]))
                self.assertEqual(
                    requests[-1][1]["filters"]["filters"][1]["value"], "paper"
                )
                self.assertEqual(
                    (await kb.search("query")).hits[0].source.title, "Title B"
                )
                leak = True
                with self.assertRaisesRegex(InferenceError, "invalid_search_scope"):
                    await ka.search("query")
                grant = ka.file_search(where={"category": "paper"})
                self.assertEqual(grant._files, frozenset({"file-A"}))
                await ka.status(a)
                with self.assertRaisesRegex(InferenceError, "revoked"):
                    await complete(
                        LUNA, Request(INPUT, hosted=(grant,), owner="team-a")
                    )
                grant = ka.file_search()
                await ka.remove(a)
                with self.assertRaisesRegex(InferenceError, "revoked"):
                    await complete(
                        LUNA, Request(INPUT, hosted=(grant,), owner="team-a")
                    )
        self.assertEqual(requests[-1][0], "/v1/vector_stores/vs_A")
        self.assertTrue(all("/v1/files" not in path for path, _ in requests))

    async def test_hosted_search_checks_before_text_and_again_after_request(self):
        allowed = True
        mode = "ok"

        async def current():
            return allowed

        def peer(req):
            nonlocal allowed
            if "/vector_stores/" in req.url.path:
                return httpx2.Response(
                    200,
                    json={
                        "id": "file-A",
                        "status": "completed",
                        "vector_store_id": "vs_A",
                        "attributes": {"yawn_file_id": "file-A"},
                    },
                )
            body = json.loads(req.content)
            assert "file_search_call.results" in body["include"]
            tool = body["tools"][0]
            assert tool["vector_store_ids"] == ["vs_A"]
            assert tool["filters"]["value"] == ["file-A"]
            assert tool["max_num_results"] == 2
            if mode == "revoked":
                allowed = False
            key = "file-B" if mode == "cross" else "file-A"
            cited = "file-B" if mode == "citation" else "file-A"
            out = response(
                {
                    "type": "file_search_call",
                    "id": "fs_1",
                    "status": "completed",
                    "queries": ["query"],
                    "results": [
                        {
                            "file_id": key,
                            "filename": "title",
                            "text": "content",
                            "score": 0.9,
                        }
                    ],
                },
                message(
                    "reply",
                    [
                        {
                            "type": "file_citation",
                            "file_id": cited,
                            "filename": "title",
                            "index": 5,
                        }
                    ],
                ),
            )
            if body["stream"]:
                return events(
                    {"type": "response.output_text.delta", "delta": "reply"},
                    {"type": "response.completed", "response": out},
                )
            return httpx2.Response(200, json=out)

        sink = AsyncMock()
        with wire(peer):
            async with (
                Client(replace(O, current=current)) as c,
                Client({"default": LUNA}) as llm,
            ):
                store = Knowledge(c, StoreRef("vs_A", "team-a"))
                await store.status(FileRef("file-A", "openai", "team-a"))
                req = Request(
                    INPUT, hosted=(store.file_search(limit=2),), owner="team-a"
                )
                result = await llm.complete(req)
                self.assertEqual(result.parts[1].citations[0].source.file_id, "file-A")
                self.assertEqual(result.parts[0].sources[0].snippet, "content")
                self.assertEqual(result.usage, {"file_searches": 1})
                for mode in ("cross", "citation", "revoked"):
                    with self.assertRaisesRegex(
                        InferenceError, "invalid_search_scope|revoked"
                    ):
                        await collect_stream(llm.stream(req), on_text=sink)
                sink.assert_not_awaited()
