"""One third-party operation, talking to a real local HTTP server."""

import asyncio
import json
import unittest

import httpx

from yawn_inference import Client, OCRPage, Provider, ocr


async def scan(http: httpx.AsyncClient, name: str, data: bytes) -> list[OCRPage]:
    reply = await http.post("/read", content=data, headers={"X-Document": name})
    reply.raise_for_status()
    return [OCRPage(row["number"] - 1, row["body"]) for row in reply.json()["sheets"]]


class Extension(unittest.IsolatedAsyncioTestCase):
    async def test_only_ocr(self):
        seen = []

        async def peer(reader, writer):
            try:
                head = await reader.readuntil(b"\r\n\r\n")
                headers = httpx.Headers(
                    line.split(b": ", 1) for line in head.split(b"\r\n")[1:-2]
                )
                payload = await reader.readexactly(int(headers["Content-Length"]))
                seen.append(
                    (
                        head.splitlines()[0],
                        headers["Authorization"],
                        headers["X-Document"],
                        payload,
                    )
                )
                sheets = [
                    {"number": i + 1, "body": line}
                    for i, line in enumerate(payload.decode().splitlines())
                ]
                body = json.dumps({"sheets": sheets[::-1]}).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: "
                    + str(len(body)).encode()
                    + b"\r\n\r\n"
                    + body
                )
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        async with await asyncio.start_server(peer, "127.0.0.1", 0) as server:
            base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/lab"
            provider = Provider("lab", "local", base_url=base, ocr=scan)
            async with Client(provider, timeout=3) as client:
                doc = await ocr(client, b"blue\ngreen", name="scan.pdf")
                self.assertEqual(
                    [(p.index, p.text) for p in doc.pages], [(0, "blue"), (1, "green")]
                )
                self.assertEqual(client.usage, {"attempts": 1})
            second = await ocr(provider, b"a\nb\nc", name="next.pdf")
            self.assertEqual([p.text for p in second.pages], ["a", "b", "c"])
            self.assertTrue(all(p.truncated is None for p in second.pages))
        self.assertEqual(
            seen,
            [
                (
                    b"POST /lab/read HTTP/1.1",
                    "Bearer local",
                    "scan.pdf",
                    b"blue\ngreen",
                ),
                (b"POST /lab/read HTTP/1.1", "Bearer local", "next.pdf", b"a\nb\nc"),
            ],
        )
