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
