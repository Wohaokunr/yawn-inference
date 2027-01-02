import asyncio
import os
import sys
from pathlib import Path

from yawn_inference import Provider, ocr


async def main():
    provider = Provider("mistral", os.environ["MISTRAL_API_KEY"])
    doc = await ocr(provider, Path(sys.argv[1]), model="mistral-ocr-latest")
    for page in doc.pages:
        print(page.index, page.format, page.text)


if __name__ == "__main__":
    asyncio.run(main())
