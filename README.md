# yawn-inference

[0.1.14 release files](https://github.com/Wohaokunr/yawn-inference/releases/tag/v0.1.14)

Asynchronous model routing, streaming and provider transports.

Choose a Route explicitly. Each Client owns its own connections, credentials, retry budget and token counters. Client.complete requests a single answer. Client.stream can retry a transient failure up to the first event. A published stream is never restarted. Use StreamCollector to combine interleaved arguments before consuming calls. DeepSeek media support is in yawn_inference.deepseek. The SDK never executes a requested tool.

## Budgeted retries

`Request(messages, token_budget=1000, input_reserve=400, max_tokens=300)` allows at most 300 output tokens for the first call. A failed attempt billed at 450 leaves 550 total, including the next 400-token prompt. The next output ceiling is 150. If the balance cannot cover the input plus one output token, Client stops with budget. A missing charge on a retryable failure stops a capped request with usage_missing. A final answer can still cost more than the estimate. Preserve the actual usage. This is one logical request, not a durable account. A custom transport owns any retries it performs internally.

As of 0.1.15, a timeout or failure before dispatch ends the request without consuming a retry or invalidating exact charges from earlier attempts. This holds for custom transports, SDK completions and streams. A dispatched request without usage still makes the total unknown.

## Sharing request capacity

The caller owns one `RequestQueue` per shared capacity limit. Supply both positive integer limits. Here, interactive and background calls share six slots and background work may occupy up to four. The default priority is `"interactive"`. Cancellation and timeouts release acquired slots. Waiting counts against the supplied timeout.

```python
from yawn_inference import Endpoint, RequestQueue

queue = RequestQueue(limit=6, background=4)

async def summarize(sdk_client, model, request, timeout):
    async with queue.slot(timeout, priority="background") as remaining:
        return await Endpoint(sdk_client, model, remaining).complete(request)
```

For a shared `Client`, use `await asyncio.wait_for(client.complete(request), remaining)` inside the slot. For streaming, keep the slot until the reader closes. Use `queue.snapshot()` to read admission counts, timeouts and wait times by priority.

## Using an existing SDK connection

`Request.max_tokens` is a positive, per-response output cap. A provider may reject a low cap. The library never raises it to a provider minimum.

As of 0.1.14, an explicit or budget-derived cap reserves the protocol fields `max_tokens`, `max_completion_tokens` and `max_output_tokens`. Setting any of those keys in `extra_body` raises `InferenceError("bad_request")` when encoding the request. Pass the limit through `Request.max_tokens`. Custom transports must honor the same cap.

Borrowed endpoints disable SDK retries when `on_attempt` is set. Stream and pool shutdown wait for the underlying close operations before propagating repeated task cancellation. This can extend shutdown past a request deadline. The owner must provide connections whose close methods terminate.

Since 0.1.11 an optional synchronous `Request(on_attempt=...)` observer runs after the final access check, immediately before each custom transport or SDK call. A callback must return without raising. Include explicit retries and choice fallback in your count. A transport attempt does not establish remote receipt. Internal retries below the SDK boundary require separate telemetry.

Read `Completion.usage` on success and `InferenceError.usage` on classified failure. Both refer to one request. `Client.complete` and `Client.stream` sum exact counters available for every attempt. A missing `total_tokens` means the total is unknown, including after a successful retry. For streams, the usage snapshot may arrive after the finish reason. Consume through the end with `collect_stream`. A usage event prevents automatic replay even if the final output is rejected. Interruption can leave usage unreported.

As of 0.1.14, `combine_usage(prior: dict[str, int] | None, current: dict[str, int]) -> dict[str, int]` also preserves a positive subtotal as `reported_tokens` when some attempts lack totals. For example, a timeout reporting 3 tokens followed by an unmetered success returns `{"reported_tokens": 3}`. The same rule applies to Client retries. Use this lower bound for reporting only. It cannot authorize another capped request. A later complete stream snapshot supersedes the provisional lower bound.

`Client.usage` accumulates all reported charges, including partial counts from failed requests. Do not add these counters to per-request usage or use their differences for concurrent requests.

When the application owns retries or a media fallback, initialize `totals = None` and update `totals = combine_usage(totals, counts)` once per attempt. Use normalized counts from the completion, classified error or `usage_tokens(response)`. Pass `{}` for an unreported attempt. Each `Client.stream` usage snapshot already includes known charges from earlier internal attempts. Never sum successive chunks.

Treat streamed text as provisional until collection finishes. Responses can supply a missing suffix on completion. A conflicting final text fails with `stream_mismatch`. A forced function choice rejects calls to other functions even after fallback. The application must still validate tool arguments and authorize dispatch. Changing assistant text or the associated calls invalidates private replay data.

Use one `Endpoint(sdk_client, model, timeout, responses=False)` per exchange. It borrows the connection and exposes the encoded parameters, response and usage for local observers. Treat all three as private. `complete(request)` and `stream(request)` share the same request options as Client. For streams the endpoint timeout applies to acquisition and each idle interval. Client additionally enforces a total deadline.

Use `await endpoint.decide(request, questions)` for named decisions. It shares authorization, timeout and usage accounting with generation. Both Chat and Responses return a normalized `Completion` from `complete` or `endpoint.result`. For replay, pass its opaque continuation to `assistant_payload`. Use `await collect_stream(endpoint.stream(request), on_text=preview)` for provisional text and a single final result. The reader closes even if the callback fails.

When a compatible provider rejects a tool choice, the endpoint can retry once with the restricted tool list within the original deadline. A token budget prevents this implicit retry. Passing `pool=pool` remembers the rejection for that provider, URL, credential, model and protocol until the pool closes. Requests without tools or with `tool_choice="none"` reject unsolicited calls. An async `current` callback on a Request or Endpoint must return True before each dispatch. Guarded requests use an SDK client view with retries disabled. Client checks access before every custom transport attempt. A custom transport that queues or retries internally must also await `request.check_access()` before sending. The calling application owns the lifetime of borrowed connections.

For this protocol fallback, `on_attempt` observes both sends. The endpoint reports usage from the accepted protocol response. Check provider records for any separate charge on the rejected request.

## Local build

Python 3.10 or newer is required. Build with `uv build`, install the wheel in a clean virtual environment, and run `python -I examples/offline.py`. Tests use the standard library and offline fixtures.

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
