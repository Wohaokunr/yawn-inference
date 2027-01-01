import json
import unittest

import httpx2
from openai import AsyncOpenAI

from yawn_inference import (
    Endpoint,
    InferenceError,
    Request,
    model_capabilities,
    request_params,
)
from yawn_inference.model import ChatReplay
from yawn_inference.openai import assistant_turn

URL = "https://api.deepseek.com/v1"
MODEL = "deepseek-flash"
READ = {
    "type": "function",
    "function": {"name": "read", "parameters": {"type": "object"}},
}
TEXT = ({"role": "user", "content": "Return JSON."},)


def encode(request, *, model=MODEL, url=URL, responses=False):
    return request_params(
        model,
        request,
        capabilities=model_capabilities(url, model),
        responses=responses,
        stream=False,
    )


class NativeTests(unittest.IsolatedAsyncioTestCase):
    def test_route_identity_and_sampling(self):
        request = Request(
            TEXT, temperature=0.4, reasoning_effort="xhigh", extra_body={"top_p": 0.5}
        )
        for url in (
            "https://other.example",
            "https://api.deepseek.com.other.example",
            "http://api.deepseek.com",
            URL + "/custom",
        ):
            body = encode(request, url=url)
            self.assertEqual(body["reasoning_effort"], "xhigh")
            self.assertEqual(body["temperature"], 0.4)
            self.assertEqual(body["extra_body"], {"top_p": 0.5})
        for model in (MODEL, "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"):
            with self.assertWarnsRegex(UserWarning, "temperature") as seen:
                body = encode(request, model=model)
            self.assertTrue(any("top_p" in str(w.message) for w in seen.warnings))
            self.assertNotIn("temperature", body)
            self.assertEqual(body["reasoning_effort"], "high")
            self.assertEqual(body["extra_body"], {"top_p": 0.95})
        with self.assertWarnsRegex(UserWarning, "top_p"):
            self.assertNotIn("extra_body", encode(request, model="deepseek-v4-pro"))
        self.assertEqual(request.extra_body, {"top_p": 0.5})
        for effort, mapped in (
            ("minimal", "low"),
            ("ultra", "max"),
            ("medium", "high"),
        ):
            self.assertEqual(
                encode(Request(TEXT, reasoning_effort=effort))["reasoning_effort"],
                mapped,
            )

    def test_protocol_specific_controls(self):
        for choice in ("required", READ):
            data = Request(
                TEXT,
                (READ,),
                tool_choice=choice,
                thinking="enabled",
                reasoning_effort="max",
            )
            with self.assertWarnsRegex(UserWarning, "disabled reasoning"):
                body = encode(data)
            self.assertEqual(body["extra_body"]["thinking"]["type"], "disabled")
            self.assertEqual(body["tools"], [READ])
            self.assertEqual(body["tool_choice"], choice)
            self.assertNotIn("reasoning_effort", body)
            response = encode(data, responses=True)
            self.assertEqual(response["reasoning"], {"effort": "max"})
            self.assertTrue(
                {"store", "prompt_cache_key", "include"}.isdisjoint(response)
            )
        data = Request(
            TEXT,
            (READ,),
            tool_choice="none",
            thinking="disabled",
            reasoning_effort="high",
            temperature=0.5,
        )
        with self.assertWarnsRegex(UserWarning, "disabled reasoning"):
            responses = encode(data, responses=True)
            chat = encode(data)
        self.assertEqual(responses["reasoning"], {"effort": "none"})
        self.assertEqual(chat["temperature"], 0.5)
        self.assertNotIn("reasoning_effort", chat)
        schema = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "object"}},
        }
        data = Request(TEXT, response_format=schema)
        with self.assertRaisesRegex(InferenceError, "unsupported_format"):
            encode(data)
        self.assertEqual(
            encode(data, responses=True)["text"]["format"]["name"], "answer"
        )
        self.assertEqual(encode(data, url="https://custom")["response_format"], schema)

    def test_file_block_and_modalities(self):
        file = {"type": "file", "file": {"file_id": "file-1"}}
        data = Request(({"role": "user", "content": [file]},))
        self.assertEqual(
            encode(data)["messages"][0]["content"][0],
            {"type": "file", "file_id": "file-1"},
        )
        self.assertEqual(
            encode(data, responses=True)["input"][0]["content"][0],
            {"type": "input_file", "file_id": "file-1"},
        )
        with self.assertRaisesRegex(InferenceError, "unsupported_modality"):
            encode(data, model="deepseek-v4-pro")
        self.assertEqual(
            encode(data, url="https://custom")["messages"][0]["content"][0], file
        )
        with self.assertRaisesRegex(InferenceError, "bad_request"):
            encode(Request(TEXT, max_tokens=393217))

    def test_native_responses_replays_only_plain_tool_reasoning(self):
        from yawn_inference.deepseek import image_reference
        from yawn_inference.openai import response_args

        self.assertEqual(
            image_reference("file-1", responses=True)["type"], "input_image"
        )
        history = [
            {"role": "assistant", "content": "ok", "reasoning_content": "hidden"}
        ]
        self.assertNotIn("hidden", str(encode(Request(tuple(history)))))
        self.assertIn(
            "hidden", str(encode(Request(tuple(history)), url="https://other"))
        )
        # Exercise the actual output-item parser with SDK objects.
        from openai.types.responses import Response

        from yawn_inference.openai import response_completion

        content = [{"type": "reasoning_text", "text": "plain"}]
        raw = Response.model_validate(
            {
                "id": "resp",
                "created_at": 1,
                "model": MODEL,
                "status": "completed",
                "object": "response",
                "output": [
                    {"type": "reasoning", "id": "r", "summary": [], "content": content},
                    {
                        "type": "function_call",
                        "call_id": "1",
                        "name": "read",
                        "arguments": "{}",
                    },
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            }
        )
        message = response_completion(raw, {}).continuation
        turn = assistant_turn(message, {"role": "assistant", "content": ""})
        params = {"model": MODEL, "messages": [turn], "tools": [READ]}
        items = response_args("t", params, native=True)["input"]
        self.assertEqual(items[0], {"type": "reasoning", "content": content})
        params.pop("tools")
        self.assertEqual(response_args("t", params, native=True)["input"], items[1:])

    async def test_sdk_files_and_inline_images(self):
        from yawn_inference.deepseek import delete_image, upload_image

        def respond(request):
            if request.method == "DELETE":
                self.assertEqual(request.url.path, "/v1/files/file-1")
                return httpx2.Response(200, json={"id": "file-1", "deleted": True})
            data = request.content
            self.assertLess(data.index(b'name="purpose"'), data.index(b'name="file"'))
            self.assertIn(b"user_data", data)
            self.assertIn(b"expires_after[seconds]", data)
            self.assertIn(b"3600", data)
            return httpx2.Response(200, json={"id": "file-1", "created_at": 1})

        async with AsyncOpenAI(
            api_key="test",
            base_url=URL,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
        ) as client:
            result = await upload_image(client, ("a.png", b"sample", "image/png"), 1)
            self.assertTrue(await delete_image(client, result.id))
        data = "data:image/png;base64,WA=="
        inline = {"type": "file", "file_data": data, "filename": "a.png"}
        request = Request(({"role": "user", "content": [inline]},))
        part = encode(request, responses=True)["input"][0]["content"][0]
        self.assertEqual((part["type"], part["image_url"]), ("input_image", data))

    async def test_sdk_tool_history_is_bound_and_private(self):
        sent = []

        def respond(request):
            sent.append(json.loads(request.content))
            return httpx2.Response(
                200,
                json={
                    "id": "id",
                    "created": 1,
                    "model": MODEL,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "ok",
                                "reasoning_content": "fixture-state",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        async with AsyncOpenAI(
            api_key="fixture",
            base_url=URL,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
        ) as sdk:
            ep = Endpoint(sdk, MODEL, 1)
            reply = await ep.complete(
                Request(TEXT, (READ,), reasoning_effort="minimal")
            )
            turn = assistant_turn(
                reply.continuation, {"role": "assistant", "content": reply.text}
            )
            self.assertNotIn("fixture-state", json.dumps(turn))
            history = (*TEXT, turn, *TEXT)
            await ep.complete(Request(history, (READ,), tool_choice="none"))
            await ep.complete(Request(history))
            await Endpoint(sdk, "deepseek-v4-pro", 1).complete(
                Request(history, (READ,))
            )
            await Endpoint(sdk, MODEL, 1, provider="other").complete(
                Request(history, (READ,))
            )
        self.assertEqual(sent[0]["reasoning_effort"], "low")
        self.assertEqual(sent[1]["messages"][1]["reasoning_content"], "fixture-state")
        self.assertNotIn("fixture-state", json.dumps(sent[2:]))

    async def test_interleaved_stream_and_last_chunk_usage(self):
        from yawn_inference import StreamCollector

        calls = [
            {
                "index": 1,
                "id": "b",
                "type": "function",
                "function": {"name": "read", "arguments": "{"},
            },
            {
                "index": 0,
                "id": "a",
                "type": "function",
                "function": {"name": "read", "arguments": "{}"},
            },
        ]
        frames = [
            {"reasoning_content": "one"},
            {"reasoning_content": "two", "tool_calls": calls},
            {"tool_calls": [{"index": 1, "function": {"arguments": "}"}}]},
            {},
        ]

        def respond(request):
            events = []
            for index, delta in enumerate(frames):
                last = index == len(frames) - 1
                row = {
                    "id": "test",
                    "model": MODEL,
                    "created": 1,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": "tool_calls" if last else None,
                        }
                    ],
                }
                if last:
                    row["usage"] = {
                        "prompt_tokens": 10,
                        "prompt_cache_hit_tokens": 8,
                        "completion_tokens": 4,
                        "completion_tokens_details": {
                            "reasoning_tokens": 2,
                            "safety_tokens": 1,
                        },
                    }
                events.append("data: " + json.dumps(row))
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text="\n\n".join([": keep-alive", *events, "data: [DONE]", ""]),
            )

        async with AsyncOpenAI(
            api_key="fixture",
            base_url=URL,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
        ) as sdk:
            ep = Endpoint(sdk, MODEL, 2)
            state = StreamCollector()
            async for part in ep.stream(Request(TEXT, (READ,))):
                state.feed(part)
            value = state.result()
            self.assertIsNone(ep.first_text_seconds)
            self.assertEqual(
                [(c.id, c.arguments) for c in value.calls], [("a", "{}"), ("b", "{}")]
            )
            assert isinstance(value.continuation, ChatReplay)
            self.assertEqual(value.continuation.reasoning_content, "onetwo")
            self.assertEqual(
                value.usage,
                {
                    "prompt_tokens": 10,
                    "cached_tokens": 8,
                    "cache_miss_tokens": 2,
                    "total_tokens": 14,
                    "completion_tokens": 4,
                    "reasoning_tokens": 2,
                    "safety_tokens": 1,
                },
            )

    async def test_failed_output_does_not_look_successful(self):
        from types import SimpleNamespace as NS
        from unittest.mock import AsyncMock

        ep = Endpoint(
            NS(chat=NS(completions=NS(create=AsyncMock()))), MODEL, 2, base_url=URL
        )
        for finish, text, kind in (
            ("aborted", "partial", "server"),
            ("insufficient_system_resource", "x", "server"),
            ("stop", "   ", "empty"),
            ("stop", "{oops", "invalid_json"),
        ):
            ep.client.chat.completions.create.return_value = NS(
                choices=[NS(message=NS(content=text), finish_reason=finish)],
                usage={"total_tokens": 7},
            )
            with self.assertRaisesRegex(InferenceError, kind):
                await ep.complete(
                    Request(TEXT, response_format={"type": "json_object"})
                )
            self.assertEqual(ep.usage, {"total_tokens": 7})

    async def test_backoff_cannot_outlive_budget(self):
        import time
        from types import SimpleNamespace as NS
        from unittest.mock import AsyncMock

        from yawn_inference.retry import complete_with_retry, retry_after_seconds

        class RateLimitError(Exception):
            response = NS(headers={"retry-after": "3", "retry-after-ms": "25000"})

        delay = retry_after_seconds(RateLimitError())
        self.assertEqual(delay, 25)
        task = AsyncMock(
            return_value=NS(
                retry_after=delay, error_kind="rate_limited", retryable=True
            )
        )
        await complete_with_retry(task, deadline=time.monotonic() + 30, pause=0)
        task.assert_awaited_once()
