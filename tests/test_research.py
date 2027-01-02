"""Dedicated and hosted requests through real HTTP and SSE encoders."""

import asyncio
import base64
import json
import struct
import unittest
import zlib
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
from wire import FLASH, LUNA, deepseek_wire, events, message, response, wire

from yawn_inference import (
    Artifact,
    Client,
    FileRef,
    HostedCall,
    InferenceError,
    Provider,
    Region,
    Request,
    Text,
    code_interpreter,
    collect_stream,
    complete,
    fetch,
    search,
    web_search,
)

P = Provider("deepseek", "test")
USER = ({"role": "user", "content": "research"},)
URL = "https://example.org/source"
ANNO = {
    "type": "url_citation",
    "url": URL,
    "title": "来源",
    "start_index": 2,
    "end_index": 4,
}
SEARCH = {
    "id": "ws_1",
    "type": "web_search_call",
    "status": "completed",
    "action": {"type": "search", "sources": [{"type": "url", "url": URL}]},
    "results": [
        {
            "type": "image_result",
            "image_url": "https://example.org/img.jpg",
            "source_website_url": URL,
            "image_width": 12,
            "image_height": 30,
        },
        {"type": "text_result", "url": URL, "snippet": "body", "title": "article"},
    ],
}


def png(*, alpha=False):
    def chunk(key, data):
        return (
            struct.pack(">I", len(data))
            + key
            + data
            + struct.pack(">I", zlib.crc32(key + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 12, 12, 8, 6 if alpha else 2, 0, 0, 0))
        + chunk(
            b"IDAT",
            zlib.compress(
                (b"\0" + (b"\0" * 4 if alpha else b"\x11\x44\x77") * 12) * 12
            ),
        )
        + chunk(b"IEND", b"")
    )


class Research(unittest.IsolatedAsyncioTestCase):
    async def test_three_images_and_ordered_content_no_generation(self):
        requests = []

        def handle(req):
            data = json.loads(req.content)
            requests.append((req.url.path, data))
            if req.url.path == "/v1/tools/fetch":
                return httpx.Response(
                    200, json={"title": "source", "content": "# text"}
                )
            assert req.url.path == "/v1/tools/search"
            if data["type"] != "image_to_image":
                return httpx.Response(200, json={"type": data["type"], "results": []})
            return httpx.Response(
                200,
                json={
                    "type": "image_to_image",
                    "results": [
                        {
                            "url": URL + str(n),
                            "image": {
                                "url": "https://example.org/t" if n else None,
                                "thumbnail_url": None,
                            },
                            "content": [
                                {"type": "text", "text": "a"},
                                {"type": "image", "img_url": "https://example.org/i"},
                                {"type": "text", "text": "b"},
                            ],
                        }
                        for n in range(3)
                    ],
                },
            )

        with deepseek_wire(handle) as clients:
            async with Client(P) as client:
                result = await search(
                    client,
                    "ocean",
                    image=png(),
                    region=Region(0.1, 0.1, 0.9, 0.9),
                    limit=3,
                    content=True,
                )
                self.assertEqual(
                    [h.source.url for h in result.hits],
                    [URL + str(n) for n in range(3)],
                )
                self.assertEqual(
                    [type(p) for p in result.hits[0].content], [Text, Artifact, Text]
                )
                self.assertEqual(result.hits[0].image.display_url, "")
                self.assertEqual(result.hits[1].image.original_url, "")
                with patch("time.time", return_value=2**40):
                    self.assertTrue(result.hits[1].image.expired)
                    self.assertFalse(result.hits[1].image.display_url)
                self.assertFalse((await search(client, "hi", images=True)).hits)
                self.assertFalse((await search(client, "hi")).hits)
                page = await fetch(client, URL)
                self.assertEqual(page.text, "# text")
                self.assertEqual(
                    client.usage,
                    {"attempts": 4, "image_searches": 1, "searches": 0, "fetches": 1},
                )
            self.assertEqual(len(clients), 1)
        self.assertEqual(len(requests), 4)
        body = requests[0][1]
        self.assertEqual(base64.b64decode(body["image"]["base64"]), png())
        self.assertEqual(body["image"]["region"]["x_min"], 0.1)
        self.assertEqual(body["query"], "ocean")
        self.assertNotIn("model", body)

    async def test_direct_errors_and_retry(self):
        for code, reason in [
            (429, "rate_limited"),
            (403, "forbidden"),
            (404, "not_found"),
            (400, "content_filter"),
        ]:
            with (
                deepseek_wire(
                    lambda _, code=code: httpx.Response(
                        code, text="Content Exists Risk"
                    )
                ),
                self.assertRaisesRegex(InferenceError, reason),
            ):
                await search(P, "hi")
        for path in (
            "test.jpg",
            "data:image/png;base64,abc",
            "https://person:pass@example.org/",
        ):
            with self.assertRaisesRegex(InferenceError, "invalid_image"):
                await search(P, image=path)
        with self.assertRaises(ValueError):
            Region(0.9, 0.9, 0.1, 0.1)
        handle = AsyncMock(
            side_effect=[
                httpx.Response(429),
                httpx.Response(200, json={"title": "x", "content": "ok"}),
            ]
        )
        with deepseek_wire(handle):
            async with Client(P, retries=1) as client:
                self.assertEqual((await fetch(client, URL)).text, "ok")
                self.assertEqual(client.usage["attempts"], 2)

    async def test_lost_hosted_response_cannot_replay_remote_actions(self):
        attempts = []

        def interrupted(req):
            attempts.append(json.loads(req.content)["stream"])
            raise httpx2.ReadError("lost response after upload", request=req)

        with wire(interrupted):
            async with Client({"default": LUNA}, retries=1) as client:
                with self.assertRaisesRegex(InferenceError, "connection"):
                    await client.complete(Request(USER, hosted=(web_search(),)))
                with self.assertRaisesRegex(InferenceError, "connection"):
                    await collect_stream(
                        client.stream(
                            Request(USER, tools=({"type": "image_generation"},))
                        )
                    )
        self.assertEqual(attempts, [False, True])

    async def test_stream_and_complete_identical_mixed_content(self):
        replies = []

        def handle(req):
            body = json.loads(req.content)
            replies.append(body)
            data = response(
                SEARCH,
                SEARCH,
                message("一\n"),
                dict(message("🐱甲乙丙", [ANNO]), id="m2"),
                usage={"input_tokens": 2, "output_tokens": 4},
            )
            if body["stream"]:
                return events(
                    {"type": "response.output_text.delta", "delta": "一\n🐱"},
                    {"type": "response.completed", "response": data},
                )
            return httpx2.Response(200, json=data)

        req = Request(
            USER, hosted=(web_search(images=3, allowed_domains=("example.org",)),)
        )
        with wire(handle):
            async with Client({"default": LUNA}) as client:
                result = await client.complete(req)
                streamed = await collect_stream(client.stream(req))
                self.assertEqual(streamed.parts, result.parts)
                self.assertEqual(streamed.text, "一\n🐱甲乙丙")
                self.assertEqual(streamed.usage, result.usage)
                self.assertEqual(client.usage["searches"], 2)
        self.assertTrue(result.searched)
        self.assertFalse(result.calls)
        action, pic, first, last = result.parts
        self.assertIsInstance(action, HostedCall)
        self.assertEqual(pic.width, 12)
        self.assertEqual(pic.source.url, URL)
        self.assertEqual(pic.call_id, action.id)
        link = last.citations[0]
        self.assertEqual(last.text[link.start : link.end], "乙丙")
        self.assertEqual(first.citations, ())
        for body in replies:
            self.assertIn("web_search_call.results", body["include"])
            self.assertIn("web_search_call.action.sources", body["include"])
            self.assertEqual(
                body["tools"][0]["search_content_types"], ["image", "text"]
            )
            self.assertEqual(
                body["tools"][0]["filters"]["allowed_domains"], ["example.org"]
            )

    async def test_flash_pro_and_revocation(self):
        flash = web_search("deepseek_web_search")
        with wire(lambda _: self.fail("unexpected network")):
            for req in (
                Request(USER, hosted=(web_search(),)),
                Request(USER, hosted=(flash,), tool_choice="required"),
                Request(USER, hosted=(flash,), response_format={"type": "json_object"}),
                Request(USER, hosted=(flash,), tools=({"type": "tool_search"},)),
                Request(USER, extra_body={"web_search_options": {}}),
            ):
                with self.assertRaises(InferenceError):
                    await complete(FLASH, req)
            with self.assertRaisesRegex(InferenceError, "revoked"):
                await complete(
                    LUNA,
                    Request(
                        USER,
                        hosted=(web_search(),),
                        current=AsyncMock(return_value=False),
                    ),
                )
        usage = {
            "server_tool_use": {
                "tool_search": 2,
                "tool_fetch": 1,
                "tool_image_search": 0,
            }
        }

        def receive(req):
            body = json.loads(req.content)
            self.assertNotIn("include", body)
            data = response(
                dict(SEARCH, kind="deep_search"), message("done"), usage=usage
            )
            self.assertEqual(
                body["tools"],
                [{"type": "deepseek_web_search"}, {"type": "deepseek_read_url"}],
            )
            return httpx2.Response(200, json=data)

        with wire(receive):
            deep = await complete(
                FLASH,
                Request(
                    USER,
                    hosted=(flash, web_search("deepseek_read_url")),
                    thinking="enabled",
                ),
            )
            self.assertEqual(
                deep.usage, {"searches": 2, "fetches": 1, "image_searches": 0}
            )
        with wire(
            lambda _: httpx2.Response(
                200,
                json=response(
                    dict(SEARCH, status="failed", error={"code": "unavailable"}),
                    message("none"),
                ),
            )
        ):
            failed = await complete(
                replace(FLASH, model="deepseek-v4-pro"),
                Request(USER, hosted=(web_search(),)),
            )
        self.assertFalse(failed.searched)
        self.assertEqual(failed.parts[0].error, "unavailable")

    async def test_chat_native_annotations_and_metering(self):
        def handle(req):
            body = json.loads(req.content)
            self.assertEqual(body["thinking"]["type"], "disabled")
            msg = {
                "role": "assistant",
                "content": "🐱甲乙丙",
                "annotations": [{"type": "url_citation", "url_citation": ANNO}],
                "server_tool_calls": [
                    {
                        "calls": [
                            {
                                "id": "s",
                                "status": "completed",
                                "kind": "search",
                                "type": "deepseek_web_search",
                                "action": {"type": "search"},
                                "sources": [{"url": URL}],
                            }
                        ]
                    }
                ],
            }
            data = {
                "id": "c",
                "model": FLASH.model,
                "object": "chat.completion",
                "choices": [{"message": msg, "finish_reason": "stop", "index": 0}],
                "usage": {"server_tool_use": {"tool_search": 1}},
            }
            if body["stream"]:
                data.update(
                    object="chat.completion.chunk",
                    choices=[{"delta": msg, "finish_reason": "stop", "index": 0}],
                )
                return httpx2.Response(
                    200,
                    text="data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n",
                    headers={"content-type": "text/event-stream"},
                )
            return httpx2.Response(200, json=data)

        with wire(handle):
            async with Client({"default": replace(FLASH, api="chat")}) as client:
                data = Request(
                    USER,
                    hosted=(web_search("deepseek_web_search"),),
                    thinking="disabled",
                )
                a = await client.complete(data)
                b = await collect_stream(client.stream(data))
                self.assertEqual(a.parts, b.parts)
                self.assertEqual(a.parts[-1].citations[0].source.url, URL)
                self.assertEqual(a.usage, b.usage)
                self.assertEqual(a.usage["searches"], 1)

    async def test_code_files_are_owned_and_cleanup_is_joined(self):
        requests = []
        p = Provider("openai", "local", owner="one")
        table = FileRef("file-table", "openai", "one", "table.csv")

        def handle(req):
            path = req.url.path
            requests.append((path, req.method))
            if path == "/v1/containers":
                self.assertEqual(json.loads(req.content)["file_ids"], ["file-table"])
                return httpx2.Response(200, json={"id": "cntr_1", "status": "running"})
            if path == "/v1/responses":
                self.assertEqual(
                    json.loads(req.content)["tools"],
                    [{"type": "code_interpreter", "container": "cntr_1"}],
                )
                code = {
                    "type": "code_interpreter_call",
                    "id": "ci_1",
                    "status": "completed",
                    "container_id": "cntr_1",
                }
                file = {
                    "type": "container_file_citation",
                    "container_id": "cntr_1",
                    "file_id": "cfile_1",
                    "filename": "sum.csv",
                    "start_index": 0,
                    "end_index": 3,
                }
                return httpx2.Response(200, json=response(code, message("sum", [file])))
            if path.endswith("/files/cfile_1/content"):
                return httpx2.Response(200, content=b"sum\n3\n")
            assert path == "/v1/containers/cntr_1" and req.method == "DELETE"
            return httpx2.Response(204)

        with wire(handle):
            with self.assertRaises(asyncio.CancelledError):
                async with code_interpreter(p, files=(table,)) as box:
                    req = Request(USER, hosted=(box.tool,), owner="one")
                    result = await complete(LUNA, req)
                    self.assertEqual(result.usage["code_runs"], 1)
                    output = result.parts[-1]
                    self.assertEqual(
                        await box.download(output, owner="one"), b"sum\n3\n"
                    )
                    with self.assertRaisesRegex(InferenceError, "wrong_owner"):
                        await box.download(output, owner="two")
                    raise asyncio.CancelledError
            with self.assertRaisesRegex(InferenceError, "expired"):
                await box.download(output, owner="one")
            with self.assertRaisesRegex(InferenceError, "revoked"):
                await complete(LUNA, req)
        self.assertEqual(requests[-1], ("/v1/containers/cntr_1", "DELETE"))
        self.assertEqual(len(requests), 4)

    async def test_protected_parameters_and_raw_inputs_do_not_dispatch(self):
        from yawn_inference import HostedTool

        requests = [
            Request(USER, hosted=(HostedTool("function"),)),
            Request(
                USER,
                tools=(
                    {
                        "type": "function",
                        "function": {"name": "x", "type": "code_interpreter"},
                    },
                ),
            ),
            Request(
                USER,
                tools=({"type": "file_search", "vector_store_ids": ["vs_unknown"]},),
            ),
            Request(
                (
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_video_reference",
                                "execution": "server",
                                "file_id": "file-1",
                            }
                        ],
                    },
                )
            ),
            *(
                Request(USER, extra_body={key: "x"})
                for key in (
                    "background_options",
                    "parallel_tool_calls",
                    "prompt_cache_key",
                    "prompt_cache_retention",
                    "max_output_tokens",
                )
            ),
        ]
        sent = []
        with wire(lambda req: sent.append(req.url.path)):
            async with Client({"default": LUNA}) as client:
                for req in requests:
                    with self.assertRaises(InferenceError):
                        await client.complete(req)
        self.assertEqual(sent, [])

    async def test_known_model_boundaries_without_probes(self):
        from wire import ASTRA

        from yawn_inference import model_capabilities

        fn = {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}},
        }
        captured = []

        def peer(req):
            captured.append(json.loads(req.content))
            return httpx2.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]
                },
            )

        chat = replace(LUNA, api="chat")
        with wire(peer):
            for route, req, kind in [
                (chat, Request(USER, tools=(fn,)), "unsupported_function_mode"),
                (
                    replace(chat, model="gpt-6.1-terra"),
                    Request(USER, tools=(fn,), reasoning_effort="none"),
                    "unsupported_function_mode",
                ),
                (
                    ASTRA,
                    Request(USER, reasoning_effort="none"),
                    "unsupported_reasoning",
                ),
                (
                    ASTRA,
                    Request(USER, extra_body={"reasoning": {"effort": "none"}}),
                    "conflicting_extra_body",
                ),
                (
                    replace(ASTRA, model="gpt-5.4-custom"),
                    Request(USER, hosted=(web_search(),)),
                    "unsupported_tool",
                ),
            ]:
                with self.assertRaisesRegex(InferenceError, kind):
                    await complete(route, req)
            self.assertEqual(captured, [])
            await complete(
                chat,
                Request(USER, tools=(fn,), max_tokens=345, reasoning_effort="none"),
            )
        self.assertEqual(captured[0]["max_completion_tokens"], 345)
        self.assertNotIn("max_tokens", captured[0])
        self.assertEqual(
            model_capabilities(
                LUNA.base_url, LUNA.model, responses=True
            ).background_windows,
            {"soonest", "2h", "8h"},
        )
        self.assertIsNone(
            model_capabilities(LUNA.base_url, "gpt-5.4-custom").json_schema
        )
        self.assertIsNone(
            model_capabilities("https://internal.invalid/v1", LUNA.model).decisions
        )
