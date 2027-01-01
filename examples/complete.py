"""用一次在线请求翻译一条通知。"""

import asyncio
import os

from yawn_inference import Route, complete

apikey = os.getenv("OPENAI_API_KEY")
if not apikey:
    raise RuntimeError("请设置 OPENAI_API_KEY")

route = Route(
    model="gpt-6-luna",
    base_url="https://api.openai.com/v1",
    key=apikey,
    api="responses",
)


async def main() -> None:
    result = await complete(route, "翻译成英文：图书馆本周六上午九点开门。")
    print(result.text)


if __name__ == "__main__":
    asyncio.run(main())
