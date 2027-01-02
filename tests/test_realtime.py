import asyncio
import base64
import json
import unittest
from importlib.util import find_spec

from wire import loopback

from yawn_inference import Client, InferenceError, Provider, VoiceTool, realtime

P = Provider("openai", "local", owner="A")
PCM = b"\x00\x00" * 2400
TOOL = VoiceTool("label", "Find a label", {"type": "object", "properties": {}})


async def send(ws, kind, **data):
    await ws.send(json.dumps({"type": kind, **data}))


async def handshake(ws, rows):
    await send(ws, "session.created")
    rows.append(json.loads(await ws.recv()))
    await send(ws, "session.updated")


async def frame(ws, ident="old"):
    await send(
        ws,
        "response.output_audio.delta",
        response_id=ident,
        item_id="audio-" + ident,
        content_index=0,
        delta=base64.b64encode(PCM).decode(),
    )


@unittest.skipUnless(find_spec("websockets"), "optional realtime extra")
class DuplexTests(unittest.IsolatedAsyncioTestCase):
    async def test_duplex_interrupt_and_tool_feedback(self):
        rows = []

        async def serve(ws):
            await handshake(ws, rows)
            for _ in range(3):
                rows.append(json.loads(await ws.recv()))
            await send(ws, "response.created", response={"id": "old"})
            await frame(ws)
            rows.append(json.loads(await ws.recv()))
            await send(
                ws,
                "response.output_audio_transcript.delta",
                response_id="old",
                item_id="audio-old",
                delta="preview",
            )
            for _ in range(2):
                rows.append(json.loads(await ws.recv()))
            await frame(ws)
            await send(
                ws,
                "response.done",
                response={
                    "id": "old",
                    "status": "cancelled",
                    "usage": {"total_tokens": 3},
                },
            )
            for _ in range(2):
                rows.append(json.loads(await ws.recv()))
            await send(ws, "response.created", response={"id": "tool"})
            await send(
                ws,
                "response.done",
                response={
                    "id": "tool",
                    "status": "completed",
                    "output": [
                        {
                            "type": "function_call",
                            "name": "label",
                            "call_id": "call",
                            "arguments": "{}",
                            "status": "completed",
                        }
                    ],
                },
            )
            for _ in range(2):
                rows.append(json.loads(await ws.recv()))
            await send(ws, "response.created", response={"id": "new"})
            await frame(ws)
            await frame(ws, "new")
            resp = {"id": "new", "status": "completed", "usage": {"total_tokens": 4}}
            await send(ws, "response.done", response=resp)
            await send(ws, "response.done", response=resp)

        async with loopback(serve), Client(P) as client:
            async with realtime(client, tools=(TOOL,)) as voice:
                with self.assertRaisesRegex(InferenceError, "empty_audio"):
                    await voice.commit()
                await voice.append(PCM)
                await voice.commit()
                self.assertEqual((await voice.receive()).kind, "started")
                audio = await voice.receive()
                self.assertEqual(audio.audio, PCM)
                with self.assertRaisesRegex(InferenceError, "invalid_playback"):
                    voice.played(audio.item_id, 101)
                voice.played(audio.item_id, 35)
                await voice.append(PCM)
                self.assertEqual((await voice.receive()).text, "preview")
                await voice.interrupt()
                self.assertEqual((await voice.receive()).kind, "interrupted")
                await voice.commit()
                self.assertEqual((await voice.receive()).response_id, "tool")
                event = await voice.receive()
                self.assertEqual(event.call.name, "label")
                with self.assertRaisesRegex(InferenceError, "unexpected_call_id"):
                    await voice.tool_output("other", "value")
                await voice.tool_output(event.call.id, "value")
                with self.assertRaisesRegex(InferenceError, "unexpected_call_id"):
                    await voice.tool_output(event.call.id, "value")
                self.assertEqual((await voice.receive()).kind, "started")
                self.assertEqual((await voice.receive()).item_id, "audio-new")
                self.assertEqual((await voice.receive()).status, "completed")
                self.assertEqual(voice.state, "open")
                with self.assertRaisesRegex(InferenceError, "disconnected"):
                    await voice.receive()
            self.assertEqual(voice.state, "disconnected")
            self.assertEqual(client.usage["total_tokens"], 7)
        self.assertIn("turn_detection", rows[0]["session"]["audio"]["input"])
        self.assertIsNone(rows[0]["session"]["audio"]["input"]["turn_detection"])
        self.assertEqual(
            [r["type"] for r in rows],
            [
                "session.update",
                "input_audio_buffer.append",
                "input_audio_buffer.commit",
                "response.create",
                "input_audio_buffer.append",
                "response.cancel",
                "conversation.item.truncate",
                "input_audio_buffer.commit",
                "response.create",
                "conversation.item.create",
                "response.create",
            ],
        )
        self.assertEqual(rows[5]["response_id"], "old")
        self.assertEqual(rows[6]["audio_end_ms"], 35)
        self.assertEqual(
            rows[-2]["item"],
            {"type": "function_call_output", "call_id": "call", "output": "value"},
        )

    async def test_cancel_joins_and_no_delivery_assumption(self):
        rows = []
        closed = asyncio.Event()
        ready = asyncio.Event()

        async def serve(ws):
            await handshake(ws, rows)
            for _ in range(3):
                await ws.recv()
            await send(ws, "response.created", response={"id": "old"})
            await frame(ws)
            await send(
                ws, "response.done", response={"id": "old", "status": "completed"}
            )
            rows.append(json.loads(await ws.recv()))
            await ws.wait_closed()
            closed.set()

        async def work():
            async with realtime(P) as voice:
                await voice.append(PCM)
                await voice.commit()
                for _ in range(3):
                    await voice.receive()
                with self.assertRaisesRegex(InferenceError, "unplayed_audio"):
                    await voice.commit()
                await voice.interrupt()
                ready.set()
                await voice.receive()

        before = asyncio.all_tasks()
        async with loopback(serve):
            task = asyncio.create_task(work())
            await asyncio.wait_for(ready.wait(), 4)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(closed.wait(), 3)
        self.assertEqual(rows[-1]["audio_end_ms"], 0)
        self.assertFalse([t for t in asyncio.all_tasks() - before if not t.done()])

    async def test_interrupt_before_created_truncates_a_late_frame(self):
        rows = []

        async def serve(ws):
            await handshake(ws, rows)
            for _ in range(4):
                rows.append(json.loads(await ws.recv()))
            await send(ws, "response.created", response={"id": "old"})
            await frame(ws)
            await frame(ws)
            rows.append(json.loads(await ws.recv()))
            await send(
                ws, "response.done", response={"id": "old", "status": "cancelled"}
            )
            await ws.wait_closed()

        async with loopback(serve):
            with self.assertRaisesRegex(OSError, "host player"):
                async with realtime(P) as voice:
                    await voice.append(PCM)
                    await voice.commit()
                    await voice.interrupt()
                    await voice.interrupt()
                    with self.assertRaisesRegex(InferenceError, "response_active"):
                        await voice.commit()
                    result = await asyncio.wait_for(voice.receive(), 4)
                    self.assertEqual(
                        (result.kind, result.response_id), ("interrupted", "old")
                    )
                    raise OSError("host player")
        self.assertEqual(rows[-2], {"type": "response.cancel"})
        self.assertEqual(
            (rows[-1]["item_id"], rows[-1]["audio_end_ms"]), ("audio-old", 0)
        )
