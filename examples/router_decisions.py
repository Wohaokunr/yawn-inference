import asyncio
import os

from yawn_inference import Provider, Question, decide


async def main():
    route = Provider("openrouter", os.environ["OPENROUTER_API_KEY"]).route(
        "typesafe/jev-1.14"
    )
    result = await decide(
        route, "我的订单什么时候发货？", questions=[Question("order", "是否涉及订单？")]
    )
    print(result["order"].type, result["order"].value, result.usage)


if __name__ == "__main__":
    asyncio.run(main())
