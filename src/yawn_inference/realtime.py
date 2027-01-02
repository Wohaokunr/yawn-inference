"""One explicit WebSocket, no reconnect or replay of application effects."""

from __future__ import annotations

import asyncio
import base64
import json
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

from .client import Client, Provider, service
from .clients import _finish_close
from .content import Invocation
from .content import Tool as VoiceTool
from .errors import InferenceError
from .usage import usage_tokens

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from openai.resources.realtime.realtime import AsyncRealtimeConnection
    from openai.types.websocket_connection_options import WebSocketConnectionOptions


REALTIME_MODEL = "gpt-realtime-2.1-mini"


def _websockets() -> None:
    try:
        import websockets.asyncio.client  # noqa: F401
    except ImportError:
        raise InferenceError(
            'python -m pip install "yawn-inference[realtime]"'
        ) from None


@asynccontextmanager
async def _connection(client: Client) -> AsyncIterator[AsyncRealtimeConnection]:
    from websockets.exceptions import WebSocketException

    options = cast(
        "WebSocketConnectionOptions",
        {
            "max_size": 4 * 1024**2,
            "max_queue": 8,
            "compression": None,
            "proxy": client.provider.proxy,
        },
    )
    from anyio import fail_after

    try:
        with fail_after(client._timeout):
            ws = (
                await client._sdk()
                .realtime.connect(
                    model=REALTIME_MODEL,
                    max_retries=0,
                    websocket_connection_options=options,
                )
                .enter()
            )
    except TimeoutError:
        raise InferenceError("timeout") from None
    except (OSError, WebSocketException):
        raise InferenceError("disconnected") from None
    try:
        yield ws
    finally:
        await _finish_close(ws.close())


async def _receive(ws: AsyncRealtimeConnection) -> dict[str, Any]:
    from websockets.exceptions import WebSocketException

    try:
        row = json.loads(await ws.recv_bytes())
    except (OSError, WebSocketException):
        raise InferenceError("disconnected") from None
    except (ValueError, UnicodeError):
        raise InferenceError("invalid_event") from None
    if not isinstance(row, dict) or not isinstance(row.get("type"), str):
        raise InferenceError("invalid_event")
    if row["type"] == "error":
        raise InferenceError("realtime_error")
    return row


def _pcm(event: dict[str, Any]) -> bytes:
    try:
        data = base64.b64decode(event.get("delta", ""), validate=True)
    except (ValueError, TypeError):
        raise InferenceError("invalid_audio") from None
    if not data or len(data) % 2:
        raise InferenceError("invalid_audio")
    return data


@dataclass(frozen=True, slots=True)
class VoiceEvent:
    kind: Literal["started", "audio", "text", "done", "interrupted", "tool"]
    response_id: str
    item_id: str = ""
    audio: bytes = field(default=b"", repr=False)
    text: str = field(default="", repr=False)
    status: str = ""
    call: Invocation | None = None
    usage: dict[str, int] = field(default_factory=dict)


class VoiceSession:
    """One reader and serialized writes. No audio queue or implicit reconnection."""

    def __init__(
        self, client: Client, ws: AsyncRealtimeConnection, names: frozenset[str]
    ) -> None:
        self._client = client
        self._ws = ws
        self._tools = names
        self._lock = asyncio.Lock()
        self._reading = False
        self._state = "open"
        self._active: str | None = None
        self._input = 0
        self._item = ""
        self._content_index = 0
        self._received = 0
        self._played = 0
        self._interrupting = False
        self._seen: set[str] = set()
        self._pending = ""

    @property
    def state(self) -> str:
        return self._state

    def _check(self) -> None:
        if self._state != "open":
            raise InferenceError(self._state)

    async def _send(self, event: dict[str, Any]) -> None:
        from anyio import fail_after
        from websockets.exceptions import WebSocketException

        self._check()
        try:
            with fail_after(self._client._timeout):
                await self._client._authorize_service()
                await self._ws.send(cast(Any, event))
        except InferenceError:
            self._state = "failed"
            raise
        except asyncio.CancelledError:
            self._state = "cancelled"
            raise
        except (OSError, WebSocketException, TimeoutError):
            self._state = "disconnected"
            raise InferenceError("disconnected") from None

    async def append(self, pcm: bytes) -> None:
        """Append signed 16-bit little-endian mono samples at 24 kHz."""
        if (
            not isinstance(pcm, bytes)
            or not pcm
            or len(pcm) % 2
            or len(pcm) > 15 * 1024**2
        ):
            raise InferenceError("invalid_pcm")
        async with self._lock:
            await self._send(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode("ascii"),
                }
            )
            self._input += len(pcm)

    async def _respond(self) -> None:
        self._active = ""
        self._item = ""
        self._received = self._played = 0
        await self._send({"type": "response.create"})

    async def commit(self) -> None:
        """End a push-to-talk turn and request one response."""
        async with self._lock:
            self._check()
            if self._active is not None or self._pending:
                raise InferenceError("response_active")
            if self._item and self._played < self._received // 48:
                raise InferenceError("unplayed_audio")
            if not self._input:
                raise InferenceError("empty_audio")
            await self._send({"type": "input_audio_buffer.commit"})
            self._input = 0
            await self._respond()

    def played(self, item_id: str, milliseconds: int) -> None:
        """Record actual playback, never the amount buffered or generated."""
        self._check()
        if (
            not item_id
            or item_id != self._item
            or type(milliseconds) != int
            or not self._played <= milliseconds <= self._received // 48
        ):
            raise InferenceError("invalid_playback")
        self._played = milliseconds

    async def _truncate(self) -> None:
        await self._send(
            {
                "type": "conversation.item.truncate",
                "item_id": self._item,
                "content_index": self._content_index,
                "audio_end_ms": self._played,
            }
        )

    async def interrupt(self) -> None:
        """Stop playback first. Drain to the interrupted event before committing another turn."""
        async with self._lock:
            self._check()
            if self._interrupting:
                return
            if self._active is not None:
                self._interrupting = True
                await self._send(
                    {
                        "type": "response.cancel",
                        **({"response_id": self._active} if self._active else {}),
                    }
                )
            if self._item and (
                self._interrupting or self._received > self._played * 48
            ):
                await self._truncate()
            if not self._interrupting:
                self._item = ""
            self._received = self._played = 0

    async def tool_output(self, call_id: str, output: str) -> None:
        """Return one authorized tool result. Never dispatch a function automatically."""
        async with self._lock:
            self._check()
            if not call_id or self._pending != call_id or not isinstance(output, str):
                raise InferenceError("unexpected_call_id")
            self._pending = ""
            await self._send(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": output,
                    },
                }
            )
            await self._respond()

    def _done(self, resp: dict[str, Any]) -> VoiceEvent | None:
        ident = resp.get("id", "")
        if not ident or ident != self._active:
            return None
        usage = usage_tokens(resp)
        self._client.usage.update(usage)
        self._active = None
        if self._interrupting:
            self._interrupting = False
            self._item = ""
            return VoiceEvent(
                "interrupted", ident, status=resp.get("status", ""), usage=usage
            )
        status = resp.get("status", "")
        calls = [
            c for c in resp.get("output") or () if c.get("type") == "function_call"
        ]
        if status == "completed" and calls:
            row = calls[0]
            name, call_id, args = (
                row.get("name"),
                row.get("call_id"),
                row.get("arguments"),
            )
            if (
                len(calls) != 1
                or name not in self._tools
                or not isinstance(call_id, str)
                or not call_id
                or call_id in self._seen
                or row.get("status") not in ("completed", None)
                or not isinstance(args, str)
            ):
                raise InferenceError("invalid_tool_calls")
            self._pending = call_id
            self._seen.add(call_id)
            return VoiceEvent(
                "tool",
                ident,
                call=Invocation(call_id, name, args),
                status=status,
                usage=usage,
            )
        return VoiceEvent("done", ident, status=status, usage=usage)

    def _apply(self, event: dict[str, Any]) -> VoiceEvent | None:
        kind = event["type"]
        if kind == "response.created":
            ident = event["response"]["id"]
            if self._active != "" or not ident:
                raise InferenceError("unexpected_response")
            self._active = ident
            return None if self._interrupting else VoiceEvent("started", ident)
        if kind == "response.done":
            return self._done(event["response"])
        ident = event.get("response_id")
        if self._interrupting or not ident or ident != self._active:
            return None
        item = event.get("item_id", "")
        if kind == "response.output_audio.delta":
            if not item or self._item and item != self._item:
                raise InferenceError("unexpected_audio")
            data = _pcm(event)
            self._item = item
            self._content_index = event.get("content_index", 0)
            self._received += len(data)
            return VoiceEvent("audio", ident, item, audio=data)
        if kind in (
            "response.output_audio_transcript.delta",
            "response.output_text.delta",
        ):
            return VoiceEvent("text", ident, item, text=event["delta"])
        return None

    async def receive(self) -> VoiceEvent:
        """Pull the next event. Cancelling a receive does not replay or consume a tool."""
        from websockets.exceptions import WebSocketException

        self._check()
        if self._reading:
            raise InferenceError("reader_active")
        self._reading = True
        try:
            while True:
                row = await _receive(self._ws)
                await self._client._authorize_service()
                async with self._lock:
                    self._check()
                    # Cancellation may win the race with the first output item.
                    if (
                        self._interrupting
                        and not self._item
                        and row["type"] == "response.output_audio.delta"
                        and row.get("response_id") == self._active
                    ):
                        self._item = row["item_id"]
                        self._content_index = row.get("content_index", 0)
                        await self._truncate()
                    event = self._apply(row)
                if event:
                    return event
        except (OSError, WebSocketException):
            self._state = "disconnected"
            raise InferenceError("disconnected") from None
        except InferenceError as exc:
            self._state = "disconnected" if exc.kind == "disconnected" else "failed"
            raise
        except (KeyError, TypeError, ValueError, AttributeError):
            self._state = "failed"
            raise InferenceError("invalid_event") from None
        finally:
            self._reading = False


@asynccontextmanager
async def realtime(
    provider: Provider | Client,
    *,
    instructions: str = "",
    tools: tuple[VoiceTool, ...] = (),
) -> AsyncIterator[VoiceSession]:
    """Own one Realtime connection. Do not replay a disconnected session."""
    from anyio import fail_after

    names = frozenset(t.name for t in tools)
    if len(names) != len(tools) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", n) for n in names
    ):
        raise InferenceError("invalid_tools")
    async with service(provider) as client:
        if client.provider.platform != "openai":
            raise InferenceError("unsupported_realtime")
        _websockets()
        await client._authorize_service()
        client.usage["attempts"] += 1
        async with _connection(client) as ws:
            voice = VoiceSession(client, ws, names)
            try:
                with fail_after(client._timeout):
                    if (await _receive(ws))["type"] != "session.created":
                        raise InferenceError("invalid_session")
                    pcm = {"type": "audio/pcm", "rate": 24000}
                    await voice._send(
                        {
                            "type": "session.update",
                            "session": {
                                "type": "realtime",
                                "instructions": instructions,
                                "output_modalities": ["audio"],
                                "audio": {
                                    "input": {"format": pcm, "turn_detection": None},
                                    "output": {"format": pcm},
                                },
                                "tools": [
                                    {
                                        "type": "function",
                                        "name": t.name,
                                        "description": t.description,
                                        "parameters": t.parameters,
                                    }
                                    for t in tools
                                ],
                                "parallel_tool_calls": False,
                            },
                        }
                    )
                    if (await _receive(ws))["type"] != "session.updated":
                        raise InferenceError("invalid_session")
            except TimeoutError:
                raise InferenceError("timeout") from None
            try:
                yield voice
            except asyncio.CancelledError:
                voice._state = "cancelled"
                raise
            finally:
                if voice.state == "open":
                    voice._state = "closed"
