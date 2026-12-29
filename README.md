# yawn-inference

Asynchronous model routing, streaming and provider transports.

Choose a Route explicitly. Each Client owns its own connections, credentials, retry budget and token counters. Client.complete requests a single answer. Client.stream can retry a transient failure up to the first event. A published stream is never restarted. Use StreamCollector to combine interleaved arguments before consuming calls. DeepSeek media support is in yawn_inference.deepseek. The SDK never executes a requested tool.

## Using an existing SDK connection

Use one `Endpoint(sdk_client, model, timeout, responses=False)` per exchange. It borrows the connection and exposes the encoded parameters, response and usage for local observers. Treat all three as private. `complete(request)` and `stream(request)` share the same request options as Client. For streams the endpoint timeout applies to acquisition and each idle interval. Client additionally enforces a total deadline.

Use `await endpoint.decide(request, questions)` for named decisions. It shares authorization, timeout and usage accounting with generation. For generation, read the normalized `Completion` from `complete` or `endpoint.result`. Only consumers that require a Chat SDK message need `endpoint.chat_message()`. Use `await collect_stream(endpoint.stream(request), on_text=preview)` for provisional text and a single final result. The reader closes even if the callback fails.

When a provider rejects a tool choice, the endpoint retries once with the restricted tool list within the original deadline. Passing `pool=pool` remembers the rejection for that provider, URL, credential, model and protocol until the pool closes. Requests without tools or with `tool_choice="none"` reject unsolicited calls. An async `current` callback on a Request or Endpoint must return True before each dispatch. Guarded requests use an SDK client view with retries disabled. Client checks access before every custom transport attempt. A custom transport that queues or retries internally must also await `request.check_access()` before sending. The calling application owns the lifetime of borrowed connections.

## Local build

Python 3.10 or newer is required. This is an unpublished candidate. Build with `uv build`, install the wheel in a clean virtual environment, and run `python -I examples/offline.py`. Tests use the standard library and offline fixtures.

## Example

```python
"""No network, credentials or application configuration."""

import asyncio

from yawn_inference import Client, Completion, Request, Route


class Echo:
    async def complete(self, route, request, timeout):
        return Completion(request.messages[-1]["content"])


async def main():
    route = Route("example", "https://example.invalid", "offline")
    async with Client({"default": route}, transport=Echo()) as client:
        result = await client.complete(Request(({"role": "user", "content": "hello"},)))
        assert result.text == "hello"
        print(result.text)


if __name__ == "__main__":
    asyncio.run(main())
```

## License

Apache-2.0, carried forward from the source project. See LICENSE and ORIGIN.md.

yawn_inference.retry.complete_with_retry handles classified non-streaming outcomes with a monotonic retry deadline. The caller controls authorization and per-call cancellation.

## DeepSeek routes

Use the configured HTTPS API root, `/v1` or `/beta` and the exact model ID. No probes, model rewrites, uploads or failover are implicit. `model_capabilities(base_url, model)` describes Flash (including its two documented aliases) and V4 Pro. Allow image/file inputs explicitly in `Route.modalities` where authorized. Pass file IDs obtained from the same account. Audio uses the separate ASR API.

`Request(thinking=..., reasoning_effort=...)` normalizes native effort levels and ignores ineffective sampling. Chat forced tools disable thinking for that request. Use `json_object` with JSON instructions and an example in the prompt, or choose Responses explicitly for JSON Schema. A malformed or blank object fails without publishing partial JSON. Tool calls are only executable after a successful finish. Use the adapter to replay the entire tool batch. Private replay is bound to the endpoint, provider, credential, model and API. Do not log wire bodies or store continuation objects.

For streams, collect the final status and usage even after seeing text. `Endpoint.first_text_seconds` measures the first non-whitespace text delta from dispatch, excluding reasoning. The SDK pool disables nested retries for Client. Retry delays respect the total deadline and server headers. Cache counts are reported tokens, and reasoning and safety tokens are subsets of output. Never add those subsets to total cost.
