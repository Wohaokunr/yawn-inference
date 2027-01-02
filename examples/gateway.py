"""Use only a gateway verified to implement strict Responses JSON Schema."""

import asyncio
import os

from yawn_inference import ModelCapabilities, Provider, Request, complete


async def main():
    gateway = Provider(
        "internal",
        os.environ["GATEWAY_API_KEY"],
        base_url=os.environ["GATEWAY_BASE_URL"],
        generation=ModelCapabilities(protocol="openai", json_schema=True),
    )
    route = gateway.route(os.environ["GATEWAY_MODEL"], api="responses")
    request = Request(
        ({"role": "user", "content": "提取城市名：南京今天晴。"},),
        output_schema={"type": "object", "properties": {"city": {"type": "string"}}},
        strict_output=True,
    )
    print((await complete(route, request)).text)


if __name__ == "__main__":
    asyncio.run(main())
