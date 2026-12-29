# yawn-inference

Asynchronous model routing, streaming and provider transports.

Choose a Route explicitly. Each Client owns its own connections, credentials, retry budget and token counters. Client.complete requests a single answer. Client.stream can retry a transient failure up to the first event. A published stream is never restarted. Use StreamCollector to combine interleaved arguments before consuming calls. DeepSeek media support is in yawn_inference.deepseek. The SDK never executes a requested tool.

## Using an existing SDK connection

Use one `Endpoint(sdk_client, model, timeout, responses=False)` per exchange. It borrows the connection and exposes the encoded parameters, response and usage for local observers. Treat all three as private. `complete(request)` and `stream(request)` share the same request options as Client. For streams the endpoint timeout applies to acquisition and each idle interval. Client additionally enforces a total deadline.

When a provider rejects a tool choice, the endpoint retries once with the restricted tool list within the original deadline. Its optional async `current` callback must return True before each dispatch. Disable SDK retries if every attempt needs a fresh check. The calling application owns the lifetime of borrowed connections.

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
