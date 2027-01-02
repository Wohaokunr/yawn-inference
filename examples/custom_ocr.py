"""A private OCR endpoint returning sheets with one-based page numbers."""

import asyncio
import os
import sys
from pathlib import Path
from urllib.parse import quote

import httpx

from yawn_inference import OCRPage, Provider, ocr


async def read_pages(http: httpx.AsyncClient, name: str, data: bytes) -> list[OCRPage]:
    response = await http.post(
        "/read", headers={"X-Document": quote(name)}, content=data
    )
    response.raise_for_status()
    return [
        OCRPage(page["number"] - 1, page["body"]) for page in response.json()["sheets"]
    ]


async def main():
    provider = Provider(
        "archive",
        os.environ["OCR_API_KEY"],
        base_url=os.environ["OCR_BASE_URL"],
        ocr=read_pages,
    )
    doc = await ocr(provider, Path(sys.argv[1]))
    for page in doc.pages:
        print(page.index, page.text)


if __name__ == "__main__":
    asyncio.run(main())
