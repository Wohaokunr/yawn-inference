from __future__ import annotations

import asyncio
import io
import json
import unittest
import wave
from dataclasses import replace
from importlib.util import find_spec
from unittest.mock import AsyncMock

import httpx
import httpx2
from wire import (
    ASTRA,
    FLASH,
    LUNA,
    deepseek_wire,
    events,
    loopback,
    message,
    response,
    wire,
)

from yawn_inference import (
    Client,
    FileRef,
    InferenceError,
    Provider,
    Request,
    code_interpreter,
    complete,
    delete_file,
    file_info,
    ocr,
    synthesize,
    temporary_file,
    transcribe,
    upload,
)

O = Provider("openai", "local", owner="group")
D = Provider("deepseek", "local", owner="group")
PCM = b"\0\0" * 240
META = {"id": "file-A", "purpose": "user_data", "filename": "report.txt", "bytes": 10}


def wavefile(rate=24000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(PCM)
    return buf.getvalue()


class FileTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_upload_shared_borrowed_expired_and_cancel(self):
        requests = []

        def peer(req):
            requests.append(req.method)
            if req.method == "POST":
                assert b"report.txt" in req.content and b"3600" in req.content
            else:
                assert req.url.path == "/v1/files/file-A"
            return httpx2.Response(200, json={**META, "deleted": True})

        copies = []

        async def use():
            async with (
                Client(O) as c,
                temporary_file(c, b"1234567890", name="report.txt") as ref,
            ):
                copies.extend(
                    await asyncio.gather(file_info(c, ref), file_info(c, ref))
                )
                self.assertEqual([f.state for f in copies], ["temporary", "temporary"])
                with self.assertRaisesRegex(InferenceError, "borrowed_file"):
                    await delete_file(c, copies[0])
                with self.assertRaisesRegex(InferenceError, "wrong_owner"):
                    await file_info(replace(O, owner="B"), ref)
                with self.assertRaisesRegex(InferenceError, "expired"):
                    await file_info(c, replace(ref, expires_at=1))
                asyncio.current_task().cancel()
                await asyncio.sleep(0)

        with wire(peer) as clients, self.assertRaises(asyncio.CancelledError):
            await asyncio.create_task(use())
        self.assertEqual(requests, ["POST", "GET", "GET", "DELETE"])
        for ref in copies:
            with self.assertRaisesRegex(InferenceError, "deleted"):
                ref.check(O)
        self.assertEqual(len(clients), 1)

    async def test_table_in_owned_container(self):
        paths = []

        def peer(req):
            path = req.url.path
            paths.append(path)
            if path == "/v1/files":
                assert b"region,count" in req.content
                return httpx2.Response(200, json={**META, "filename": "table.csv"})
            if path == "/v1/containers":
                assert json.loads(req.content)["file_ids"] == ["file-A"]
                return httpx2.Response(200, json={"id": "cntr_A"})
            assert req.method == "DELETE"
            return httpx2.Response(200, json={"id": "file-A", "deleted": True})

        with wire(peer):
            async with (
                Client(O) as client,
                temporary_file(client, b"region,count\nA,3\n", name="table.csv") as doc,
                code_interpreter(client, files=(doc,)) as container,
            ):
                self.assertEqual(container.id, "cntr_A")
        self.assertEqual(paths[-2:], ["/v1/containers/cntr_A", "/v1/files/file-A"])

    async def test_image_upload_limits_are_independent_of_ocr(self):
        class LargeScan(bytes):
            def __len__(self):
                return 64 * 1024**2 + 1

        def unexpected(req):
            self.fail(f"should reject before sending {req.url.path}")

        with deepseek_wire(unexpected):
            async with Client(D) as client:
                for name in ("scan.png", "scan.tiff"):
                    with self.assertRaisesRegex(InferenceError, "invalid_file_size"):
                        await upload(
                            client,
                            LargeScan(b"data"),
                            name=name,
                            purpose="text_recognition",
                        )
                self.assertEqual(client.usage["attempts"], 0)

    async def test_ocr_and_file_qa_both_protocols(self):
        rows = [
            {"index": 1, "finish_reason": "length", "text": "<｜box｜>"},
            {"index": 0, "finish_reason": "stop", "text": "正文"},
        ]

        def native(req):
            if req.url.path.endswith("/ocr"):
                if b"timeout.pdf" in req.content:
                    return httpx.Response(
                        200, json={"error": {"code": "gateway_timeout_error"}}
                    )
                return httpx.Response(
                    200,
                    text="\n"
                    + json.dumps(
                        {
                            "pages": rows,
                            "page_count": 2,
                            "id": "ocr-A",
                            "purpose": "rich_layout_recognition",
                            "usage": {"total_tokens": 30},
                        }
                    ),
                )
            assert req.content.index(b'name="purpose"') < req.content.index(
                b'name="file"'
            )
            assert b"text_recognition" in req.content
            return httpx.Response(
                200,
                json={**META, "purpose": "text_recognition", "filename": "report.pdf"},
            )

        def peer(req):
            self.assertEqual(
                json.loads(req.content)["input"][0]["content"][1],
                {"type": "input_file", "file_id": "file-A"},
            )
            return httpx2.Response(200, json=response(message("p1")))

        with deepseek_wire(native) as clients, wire(peer):
            async with Client(D) as c:
                pdf = b"%PDF-1.7"
                doc = await ocr(
                    c, pdf, name="report.pdf", purpose="rich_layout_recognition"
                )
                self.assertTrue(doc.pages[1].truncated)
                self.assertEqual(doc.pages[0].text, "正文")
                self.assertEqual(
                    doc.usage, {"ocr_pages": 2, "reference_total_tokens": 30}
                )
                with self.assertRaisesRegex(InferenceError, "timeout"):
                    await ocr(c, pdf, name="timeout.pdf")
                with self.assertRaisesRegex(InferenceError, "unsupported_file"):
                    await upload(c, pdf, name="report.pdf")
                ref = await upload(
                    c, pdf, name="report.pdf", purpose="text_recognition"
                )
            for route, borrowed in [
                (replace(FLASH, modalities=LUNA.modalities), ref),
                (LUNA, FileRef("file-A", "openai", "group")),
            ]:
                content = [{"type": "text", "text": "page?"}, borrowed.part()]
                req = Request(({"role": "user", "content": content},), owner="group")
                self.assertEqual((await complete(route, req)).text, "p1")
                with self.assertRaisesRegex(InferenceError, "wrong_owner"):
                    await complete(route, replace(req, owner="elsewhere"))
        self.assertEqual(len(clients), 1)

    async def test_real_responses_audio_roles_files_and_limits(self):
        sent = []

        def peer(req):
            sent.append(json.loads(req.content))
            return httpx2.Response(200, json=response(message("heard")))

        inline = {
            "type": "input_audio",
            "input_audio": {"format": "pcm", "data": "AAA=", "sample_rate": 16000},
        }
        ref = FileRef("file-a", "openai", "group", "talk.wav")
        req = Request(
            (
                {"role": "user", "content": [inline]},
                {
                    "role": "tool",
                    "tool_call_id": "call",
                    "content": [ref.part("audio")],
                },
            ),
            owner="group",
        )
        with wire(peer):
            await complete(ASTRA, req)
            with self.assertRaisesRegex(InferenceError, "unsupported_modality"):
                await complete(replace(LUNA, modalities=ASTRA.modalities), req)
            with self.assertRaisesRegex(InferenceError, "unsupported_modality"):
                await complete(
                    ASTRA, Request(({"role": "assistant", "content": [inline]},))
                )
            for rate in (7999, 48001, True):
                with self.assertRaisesRegex(InferenceError, "invalid_pcm"):
                    await complete(
                        ASTRA,
                        Request(
                            (
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            **inline,
                                            "input_audio": {
                                                **inline["input_audio"],
                                                "sample_rate": rate,
                                            },
                                        }
                                    ],
                                },
                            )
                        ),
                    )
        user, tool = sent[0]["input"]
        self.assertEqual(
            user["content"][0],
            {
                "type": "input_audio",
                "audio_url": "data:audio/pcm;base64,AAA=",
                "format": {"type": "audio/pcm", "sample_rate": 16000},
            },
        )
        self.assertEqual(tool["output"], [{"type": "input_audio", "file_id": "file-a"}])
        self.assertEqual(len(sent), 1)


class SpeechTests(unittest.IsolatedAsyncioTestCase):
    async def test_original_recording_and_multipart(self):
        def peer(req):
            assert b"gpt-transcribe" in req.content
            assert req.url.path == "/v1/audio/transcriptions"
            return httpx2.Response(
                200,
                json={
                    "text": "hi",
                    "languages": [{"code": "en"}],
                    "usage": {"type": "duration", "seconds": 3},
                },
            )

        def native(req):
            if req.url.path.endswith("tts"):
                return httpx.Response(200, content=wavefile())
            return httpx.Response(200, json={"text": "hi", "duration_ms": 3001})

        with wire(peer), deepseek_wire(native) as clients:
            clip = wavefile()
            value = await transcribe(O, clip)
            self.assertEqual(
                (value.text, value.languages, value.usage),
                ("hi", ("en",), {"audio_seconds": 3}),
            )
            async with Client(D) as c:
                result = await transcribe(c, clip)
                self.assertEqual(result.usage, {"audio_seconds": 4})
                for clip in (wavefile(1000), wavefile()[:-2]):
                    with self.assertRaisesRegex(InferenceError, "invalid_audio"):
                        await transcribe(c, clip)
                sink = AsyncMock()
                audio = await synthesize(c, "中a", format="wav", on_audio=sink)
                sink.assert_awaited_once_with(wavefile())
                self.assertEqual(audio.usage["speech_characters"], 3)
                with self.assertRaisesRegex(InferenceError, "invalid_tts_input"):
                    await synthesize(c, "中" * 5001)
        self.assertEqual(len(clients), 1)

    async def test_borrowed_native_audio_errors_keep_the_host_contract(self):
        from yawn_inference.deepseek import DeepSeekClient, DeepSeekError

        truncated = wavefile()[:-2]
        with deepseek_wire(lambda _: httpx.Response(200, content=truncated)):
            async with DeepSeekClient("local") as native:
                with self.assertRaisesRegex(DeepSeekError, "invalid_audio"):
                    await native.asr(truncated)
                with self.assertRaisesRegex(DeepSeekError, "audio_interrupted"):
                    await native.tts("test")

    async def test_wav_metadata_and_incomplete_final_frame(self):
        wav = wavefile(16000)
        with deepseek_wire(lambda _: httpx.Response(200, content=wav)):
            audio = await synthesize(D, "say", format="wav")
        self.assertEqual((audio.sample_rate, audio.channels), (16000, 1))
        # Streaming RIFF headers may leave lengths unset. PCM frames still have to be complete.
        streamed = wav[:4] + b"\xff" * 4 + wav[8:40] + b"\xff" * 4 + wav[44:]
        with deepseek_wire(lambda _: httpx.Response(200, content=streamed)):
            self.assertEqual((await synthesize(D, "say", format="wav")).data, streamed)
        with (
            deepseek_wire(lambda _: httpx.Response(200, content=streamed[:-1])),
            self.assertRaisesRegex(InferenceError, "audio_interrupted"),
        ):
            await synthesize(D, "say", format="wav")

    async def test_sse_requires_done(self):
        delta = {"type": "transcript.text.delta", "delta": "preview"}
        final = {
            "type": "transcript.text.done",
            "text": "actual",
            "usage": {"type": "tokens", "total_tokens": 5},
        }
        sink = AsyncMock()
        with wire(lambda _: events(delta, final)):
            out = await transcribe(O, wavefile(), on_text=sink)
        self.assertEqual(out.text, "actual")
        self.assertEqual(out.usage["total_tokens"], 5)
        sink.assert_awaited_once_with("preview")
        with (
            wire(lambda _: events(delta)),
            self.assertRaisesRegex(InferenceError, "stream_interrupted"),
        ):
            await transcribe(O, wavefile(), on_text=sink)
        with (
            deepseek_wire(lambda _: httpx.Response(200, content=wavefile()[:-15])),
            self.assertRaisesRegex(InferenceError, "audio_interrupted"),
        ):
            await synthesize(D, "say", format="wav")


@unittest.skipUnless(find_spec("websockets"), "optional realtime extra")
class SpeechSockets(unittest.IsolatedAsyncioTestCase):
    async def test_realtime_speech_requires_done(self):
        frames = []

        async def serve(ws):
            frames.append((ws.request.path, json.loads(await ws.recv())))
            await ws.send(
                json.dumps({"type": "response.output_audio.delta", "delta": "AAA="})
            )
            if len(frames) == 1:
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.done",
                            "response": {
                                "status": "completed",
                                "usage": {"total_tokens": 3},
                            },
                        }
                    )
                )

        async with loopback(serve):
            audio = await synthesize(O, "read it")
            self.assertEqual(
                (audio.format, audio.data, audio.usage),
                ("pcm", b"\0\0", {"total_tokens": 3}),
            )
            path, event = frames[0]
            self.assertIn("model=gpt-realtime-2.1-mini", path)
            self.assertEqual(
                event["response"]["input"][0]["content"][0]["text"], "read it"
            )
            with self.assertRaisesRegex(InferenceError, "disconnected"):
                await synthesize(O, "another")
        self.assertEqual(len(frames), 2)

    async def test_socket_duplex_and_opus_packets(self):
        received = []
        spoken = asyncio.Event()

        async def serve(ws):
            received.append(json.loads(await ws.recv()))
            await ws.send(b"packet-1")
            received.append(json.loads(await ws.recv()))
            received.append(json.loads(await ws.recv()))
            await ws.send(b"packet-2")
            await ws.send('{"event":"finish","code":"success"}')

        async def words():
            yield "中"
            await asyncio.wait_for(spoken.wait(), 2)
            yield "a"

        async def hear(data):
            spoken.set()

        async with loopback(serve, deepseek=True):
            audio = await synthesize(D, words(), format="opus", on_audio=hear)
        self.assertFalse(audio.data)
        self.assertEqual(audio.packets, (b"packet-1", b"packet-2"))
        self.assertEqual(received[-1], {"event": "finish_text"})
        self.assertEqual(audio.usage, {"speech_characters": 3})

    async def test_cancel_closes_socket_and_joins_producer(self):
        sent, closed = asyncio.Event(), asyncio.Event()

        async def serve(ws):
            await ws.recv()
            sent.set()
            await ws.wait_closed()
            closed.set()

        async def words():
            yield "one"
            await asyncio.Event().wait()

        async with loopback(serve, deepseek=True):
            initial = asyncio.all_tasks()
            job = asyncio.create_task(synthesize(D, words()))
            await asyncio.wait_for(sent.wait(), 3)
            job.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await job
            await asyncio.wait_for(closed.wait(), 3)
        self.assertFalse([t for t in asyncio.all_tasks() - initial if not t.done()])
