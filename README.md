# yawn-inference

Asynchronous model routing, streaming and provider transports.

Choose a Route explicitly. Each Client owns its own connections, credentials, retry budget and token counters. Client.complete requests a single answer. Client.stream emits incremental output and never restarts a stream. Use StreamCollector to combine interleaved arguments before consuming calls. DeepSeek media support is in yawn_inference.deepseek. The SDK never executes a requested tool.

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
