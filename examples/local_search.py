"""用同一次 Embeddings 请求编码资料和问题，在本地按余弦相似度排序。"""

import asyncio
import math
import os
import sys

from yawn_inference import Provider, embed


def cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    length = math.hypot(*a) * math.hypot(*b)
    if not length:
        raise ValueError("零向量没有方向")
    return sum(x * y for x, y in zip(a, b, strict=True)) / length


async def main(question: str) -> None:
    documents = ("苔藓靠孢子繁殖。", "蚂蚁用信息素标记路线。", "候鸟会利用地磁场导航。")
    provider = Provider("openai", os.environ["OPENAI_API_KEY"])
    result = await embed(provider, [question, *documents], dimensions=512)
    query, *rows = result.vectors
    for score, text in sorted(
        ((cosine(query, row), text) for row, text in zip(rows, documents, strict=True)),
        reverse=True,
    ):
        print(f"{score:.3f}", text)
    print(result.model, result.dimensions, result.usage)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
