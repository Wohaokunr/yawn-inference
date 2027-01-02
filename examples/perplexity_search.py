import asyncio
import os

from yawn_inference import Provider, search


async def main():
    provider = Provider("perplexity", os.environ["PERPLEXITY_API_KEY"])
    result = await search(provider, "Python 3.10 asyncio", limit=3)
    for hit in result.hits:
        print(hit.source.title, hit.source.url, hit.source.snippet)


if __name__ == "__main__":
    asyncio.run(main())
