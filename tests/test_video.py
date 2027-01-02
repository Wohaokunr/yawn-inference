import io
import json
import unittest
import wave
from dataclasses import replace
from unittest.mock import AsyncMock

import httpx2
from test_research import png
from wire import message, response, wire

from yawn_inference import (
    Client,
    Clip,
    FileRef,
    Frame,
    InferenceError,
    LocalVideo,
    Provider,
    Segment,
    VideoEvidence,
    analyze_video,
)

P = Provider("openai", "local", owner="lecture")
FILE = FileRef("file-video", "openai", "lecture", "movie.mp4", "user_data")
REQUEST = {
    "type": "video_read_call",
    "call_id": "call",
    "id": "vrc_1",
    "execution": "server",
    "status": "completed",
    "file_id": "file-video",
    "start_seconds": 1,
    "end_seconds": 3,
    "modalities": ["frames", "audio"],
    "compression": 0.05,
    "frames": {
        "fps": 2,
        "size": {"width": 12, "height": 12},
        "crop": {"x": 1, "y": 2, "width": 24, "height": 24},
    },
}
OUTPUT = {
    "type": "video_read_call_output",
    "call_id": "call",
    "id": "out",
    "execution": "server",
    "status": "completed",
    "output": {
        "frames": [{"timestamp_seconds": 1.51}],
        "audio": {"start_seconds": 1.01},
    },
}
CLIENT = {**REQUEST, "execution": "client", "video_id": "lecture"}
del CLIENT["file_id"]
META = {
    "type": "video_metadata_call",
    "call_id": "meta",
    "id": "vm_1",
    "execution": "client",
    "video_id": "lecture",
}


def reply(*rows):
    return httpx2.Response(
        200, json=response(*rows, model="gpt-6.3-astra", usage={"total_tokens": 5})
    )


class VideoTests(unittest.IsolatedAsyncioTestCase):
    async def test_hosted_evidence_comes_from_outputs(self):
        sent = []
        answers = [
            (REQUEST, OUTPUT),
            (REQUEST,),
            (REQUEST, {**OUTPUT, "output": "no evidence"}),
            (REQUEST, {**OUTPUT, "output": {"audio": {"start_seconds": 1}}}),
            (REQUEST, {**OUTPUT, "output": {"audio": {"start_seconds": 3}}}),
        ]

        def peer(req):
            sent.append(json.loads(req.content))
            return reply(*answers.pop(0), message("seen"))

        with wire(peer):
            result = await analyze_video(P, FILE, "1.5?")
            read = result.parts[0]
            self.assertIsInstance(read, VideoEvidence)
            self.assertTrue(read.near(1.5, tolerance=0.02))
            self.assertFalse(read.near(2.0, tolerance=0.1))
            self.assertEqual(
                (read.read.start, read.timestamps, read.audio_start, read.audio_end),
                (1, (1.51,), 1.01, None),
            )
            self.assertEqual(result.usage["video_frames"], 1)
            for _ in range(3):
                result = await analyze_video(P, FILE, "1.5?")
                self.assertFalse(result.parts[0].timestamps)
            with self.assertRaisesRegex(InferenceError, "unexpected_audio"):
                await analyze_video(P, FILE, "1.5?")
        body = sent[0]
        self.assertEqual(body["tools"], [{"type": "video_read", "execution": "server"}])
        self.assertEqual(
            body["input"][0]["content"][0],
            {
                "type": "input_video_reference",
                "execution": "server",
                "file_id": "file-video",
            },
        )
        self.assertFalse(body["store"])
        with (
            wire(lambda _: reply(REQUEST, {**OUTPUT, "call_id": "other"})),
            self.assertRaisesRegex(InferenceError, "invalid_video_pair"),
        ):
            await analyze_video(P, FILE, "q")

    async def test_client_metadata_frames_sound_and_missing(self):
        audio = io.BytesIO()
        with wave.open(audio, "wb") as track:
            track.setparams((1, 2, 24000, 0, "NONE", ""))
            track.writeframes(b"\0\0" * 48000)

        async def read(req):
            self.assertEqual(req.crop, (1, 2, 24, 24))
            self.assertEqual(req.size, (12, 12))
            self.assertEqual(req.fps, 2)
            if req.call_id == "missing":
                return None
            return Segment(
                tuple(Frame(t, png()) for t in [1.01, 1.51, 2.01, 2.51]),
                Clip(1, audio.getvalue()),
            )

        source = LocalVideo("lecture", "lecture", 10, 1920, 1080, 30, True, read)
        sent = []
        answers = [
            (META,),
            (
                {
                    "type": "reasoning",
                    "id": "rs",
                    "summary": [],
                    "encrypted_content": "opaque",
                },
                CLIENT,
                {**CLIENT, "id": "vrc_2", "call_id": "missing"},
            ),
            (message("done"),),
        ]

        def peer(req):
            sent.append(json.loads(req.content))
            return reply(*answers.pop(0))

        with wire(peer):
            async with Client(P) as c:
                result = await analyze_video(c, source, "moment?", max_rounds=3)
                self.assertEqual(c.usage["attempts"], 3)
                self.assertEqual(
                    result.usage,
                    {"video_reads": 2, "video_frames": 4, "total_tokens": 15},
                )
                self.assertEqual(
                    (result.parts[0].audio_start, result.parts[0].audio_end), (1, 3)
                )
                self.assertFalse(result.parts[1].timestamps)
        self.assertEqual(sent[1]["input"][-1]["type"], "video_metadata_call_output")
        self.assertEqual(sent[1]["input"][-1]["output"]["source_fps"], 30)
        body = sent[2]
        self.assertFalse(body["store"])
        self.assertEqual(body["include"], ["reasoning.encrypted_content"])
        self.assertEqual(body["input"][-5]["encrypted_content"], "opaque")
        self.assertEqual(body["input"][-4]["compression"], 0.05)
        self.assertEqual(body["input"][-2]["call_id"], "call")
        output = body["input"][-2]["output"]
        self.assertEqual(output["frames"][1]["timestamp_seconds"], 1.51)
        self.assertTrue(
            output["audio"]["audio_url"].startswith("data:audio/wav;base64,")
        )
        self.assertIsInstance(body["input"][-1]["output"], str)

    async def test_wrong_owner_foreign_id_and_frame_order(self):
        reader = AsyncMock(return_value=Segment((Frame(1.2, png()), Frame(1.1, png()))))
        source = LocalVideo("lecture", "lecture", 4, 128, 128, 24, False, reader)
        with wire(lambda _: reply(CLIENT)):
            with self.assertRaisesRegex(InferenceError, "wrong_owner"):
                await analyze_video(P, replace(source, owner="foreign"), "q")
            with self.assertRaisesRegex(InferenceError, "invalid_video_call"):
                await analyze_video(P, replace(source, id="other"), "q")
            reader.assert_not_awaited()
            with self.assertRaisesRegex(InferenceError, "invalid_frame_order"):
                await analyze_video(P, source, "q")
