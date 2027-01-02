"""Exercise the installed SDK. Only the HTTP peer is synthetic."""

from contextlib import asynccontextmanager, contextmanager, nullcontext
from unittest.mock import patch

import httpx2
from openai import AsyncOpenAI

from yawn_inference import Route

OPENAI = "https://api.openai.com/v1"
LUNA = Route(
    "gpt-6-luna",
    OPENAI,
    "local",
    api="responses",
    modalities=frozenset({"text", "image", "file"}),
)
ASTRA = Route(
    "gpt-6.3-astra",
    OPENAI,
    "local",
    api="responses",
    modalities=frozenset({"text", "image", "file", "audio", "video"}),
)
FLASH = Route("deepseek-flash", "https://api.deepseek.com", "local", api="responses")


@contextmanager
def wire(handle):
    clients = []

    def create(base_url, api_key, *, proxy, retry):
        assert not retry
        http = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
        clients.append(http)
        return AsyncOpenAI(
            api_key="local", base_url=base_url, http_client=http, max_retries=0
        )

    with patch("yawn_inference.clients.new_client", create):
        yield clients
    assert all(client.is_closed for client in clients)


def response(*output, **attrs):
    return {
        "id": "resp_synthetic",
        "object": "response",
        "created_at": 1,
        "model": LUNA.model,
        "status": "completed",
        "output": list(output),
        **attrs,
    }


def message(text, annotations=()):
    return {
        "type": "message",
        "id": "msg",
        "status": "completed",
        "role": "assistant",
        "content": [
            {"type": "output_text", "text": text, "annotations": list(annotations)}
        ],
    }


@contextmanager
def deepseek_wire(handle):
    import httpx

    clients = []
    client = httpx.AsyncClient

    class Peer(client):
        def __init__(self, **kw):
            kw["transport"] = httpx.MockTransport(handle)
            super().__init__(**kw)
            clients.append(self)

    with patch("httpx.AsyncClient", Peer):
        yield clients
    assert all(c.is_closed for c in clients)


def events(*rows):
    import json

    data = "".join(f"event: {row['type']}\ndata: {json.dumps(row)}\n\n" for row in rows)
    return httpx2.Response(
        200, text=data, headers={"content-type": "text/event-stream"}
    )


@asynccontextmanager
async def loopback(handler, *, deepseek=False):
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    async with serve(handler, "127.0.0.1", 0) as server:
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        clients = []

        def make(base_url, key, *, proxy, retry):
            clients.append(
                AsyncOpenAI(
                    api_key="local",
                    base_url=base_url,
                    websocket_base_url=url + "/v1",
                    max_retries=0,
                )
            )
            return clients[-1]

        def direct(target, **kw):
            assert target.startswith("wss://api.deepseek.com/v1/tools/tts?")
            return connect(url + target.split(".com", 1)[1], **kw)

        with (
            patch("yawn_inference.clients.new_client", make),
            patch("websockets.asyncio.client.connect", direct)
            if deepseek
            else nullcontext(),
        ):
            yield
        assert all(c.is_closed() for c in clients)


@asynccontextmanager
async def http_server(respond):
    """A loopback HTTP/1.1 peer. Keep sockets open to distinguish TCP and SDK reuse."""
    import asyncio
    import json

    import httpx

    active = set()
    connections = []

    async def serve(reader, writer):
        active.add(writer)
        connections.append(writer)
        try:
            while line := await reader.readline():
                method, path, _ = line.decode().split()
                headers = httpx.Headers(
                    row.split(b": ", 1)
                    for row in (await reader.readuntil(b"\r\n\r\n")).split(b"\r\n")[:-2]
                )
                data = await reader.readexactly(int(headers.get("Content-Length", 0)))
                status, value = await respond(method, path, headers, data)
                if isinstance(value, bytes):
                    body, kind = value, "text/event-stream"
                else:
                    body, kind = json.dumps(value).encode(), "application/json"
                writer.write(
                    f"HTTP/1.1 {status} Test\r\nContent-Type: {kind}\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            active.remove(writer)
            writer.close()

    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        try:
            yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}", connections
        finally:
            for writer in active:
                writer.close()
            await asyncio.gather(
                *(w.wait_closed() for w in connections), return_exceptions=True
            )
