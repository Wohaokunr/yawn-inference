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
            body = encode(request, model=model)
            self.assertNotIn("temperature", body)
            self.assertEqual(body["reasoning_effort"], "high")
            self.assertEqual(body["extra_body"], {"top_p": 0.95})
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
        self.assertEqual(encode(data, responses=True)["reasoning"], {"effort": "none"})
        self.assertEqual(encode(data)["temperature"], 0.5)
        self.assertNotIn("reasoning_effort", encode(data))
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
