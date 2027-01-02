"""设置 OPENAI_API_KEY 后运行。每条通知随翻译指令发往 OpenAI，按请求计费。"""

import asyncio
import os
import sys

from yawn_inference import Client, Provider


async def main(notices: list[str]) -> None:
    service = Provider("openai", os.environ["OPENAI_API_KEY"])
    route = service.route("gpt-6-luna", api="responses")
    async with Client(route) as client:
        for notice in notices:
            result = await client.complete("翻译成英文：" + notice)
            print(result.text)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or ["图书馆本周六上午九点开门。"]))
