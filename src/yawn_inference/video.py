"""Stateless video reads. A request interval is not evidence of a returned frame."""

from __future__ import annotations

import base64
import io
import math
import wave
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from .client import Client, Provider, service
from .content import Part, VideoEvidence, VideoRead
from .errors import InferenceError
from .files import FileRef
from .images import _format
from .model import Completion
from .usage import combine_usage, usage_tokens

VIDEO_MODEL = "gpt-6.3-astra"


@dataclass(frozen=True, slots=True)
class Frame:
    timestamp: float
    data: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class Clip:
    start: float
    data: bytes = field(repr=False)
    format: Literal["wav", "m4a"] = "wav"
    duration: float | None = None


@dataclass(frozen=True, slots=True)
class Segment:
    frames: tuple[Frame, ...] = ()
    audio: Clip | None = None


@dataclass(frozen=True, slots=True)
class LocalVideo:
    id: str
    owner: str = field(repr=False)
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    read: Callable[[VideoRead], Awaitable[Segment | None]] = field(repr=False)


def _number(value: Any) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise InferenceError("invalid_video_timestamp")
    return value


def video_params(
    provider: Provider, video: FileRef | LocalVideo, question: str, limit: int
) -> dict[str, Any]:
    provider.require_owner(video.owner)
    if (
        provider.platform != "openai"
        or not question.strip()
        or not 1 <= len(video.id.encode()) <= 64
        or type(limit) != int
        or limit <= 0
    ):
        raise InferenceError("invalid_video_request")
    if isinstance(video, FileRef):
        video.check(provider)
        if video.purpose not in ("", "user_data"):
            raise InferenceError("unsupported_file")
        reference = {"execution": "server", "file_id": video.id}
    else:
        if (
            not _number(video.duration)
            or not _number(video.fps)
            or min(video.width, video.height) <= 0
        ):
            raise InferenceError("invalid_video_metadata")
        reference = {"execution": "client", "video_id": video.id}
    return {
        "model": VIDEO_MODEL,
        "store": False,
        "max_output_tokens": limit,
        "tools": [{"type": "video_read", "execution": reference["execution"]}],
        "include": ["reasoning.encrypted_content"],
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_video_reference", **reference},
                    {"type": "input_text", "text": question},
                ],
            }
        ],
    }


def _request(call: Any, source: str, execution: str) -> VideoRead:
    ref = call.file_id if execution == "server" else call.video_id
    if (
        call.status != "completed"
        or call.execution != execution
        or ref != source
        or not call.call_id
    ):
        raise InferenceError("invalid_video_call")
    start, end = _number(call.start_seconds), _number(call.end_seconds)
    modes = tuple(call.modalities or ())
    if start >= end or not modes or not set(modes) <= {"frames", "audio"}:
        raise InferenceError("invalid_video_range")
    frames = call.frames
    fps = size = crop = None
    if frames:
        fps = _number(frames.fps)
        if not fps:
            raise InferenceError("invalid_frame_rate")
        if s := frames.size:
            size = (s.width, s.height)
            if min(size) <= 0:
                raise InferenceError("invalid_frame_size")
        if box := frames.crop:
            crop = (box.x, box.y, box.width, box.height)
            if min(box.x, box.y) < 0 or min(box.width, box.height) < 1:
                raise InferenceError("invalid_crop")
    if execution == "client" and "frames" in modes and not fps:
        raise InferenceError("missing_frame_rate")
    return VideoRead(
        call.call_id, source, start, end, modes, fps, size, crop, call.compression
    )


def _times(req: VideoRead, stamps: tuple[float, ...]) -> None:
    previous = -1.0
    for stamp in stamps:
        if not req.start <= _number(stamp) < req.end or stamp <= previous:
            raise InferenceError("invalid_frame_order")
        previous = stamp


def hosted_video(raw: Any, video_id: str) -> Completion:
    from .openai import response_completion

    usage = usage_tokens(raw)
    requests: dict[str, VideoRead] = {}
    reads: dict[str, VideoEvidence] = {}
    for item in raw.output or ():
        if item.type == "video_read_call":
            req = _request(item, video_id, "server")
            if req.call_id in requests:
                raise InferenceError("duplicate_video_call")
            requests[req.call_id] = req
        elif item.type == "video_read_call_output":
            if (
                item.execution != "server"
                or item.call_id in reads
                or item.call_id not in requests
            ):
                raise InferenceError("invalid_video_pair")
            req = requests[item.call_id]
            out = item.output
            if item.status != "completed" or not out or isinstance(out, str):
                reads[item.call_id] = VideoEvidence(req)
                continue
            stamps = tuple(frame.timestamp_seconds for frame in out.frames or ())
            _times(req, stamps)
            start = _number(out.audio.start_seconds) if out.audio else None
            if stamps and "frames" not in req.modalities:
                raise InferenceError("unexpected_frame")
            if start is not None and (
                "audio" not in req.modalities or not req.start <= start < req.end
            ):
                raise InferenceError("unexpected_audio")
            # Hosted audio often reports only a start. Never infer its end from the request.
            reads[item.call_id] = VideoEvidence(req, stamps, start)
    evidence = {k: reads.get(k, VideoEvidence(v)) for k, v in requests.items()}
    usage.update(
        video_reads=len(requests),
        video_frames=sum(len(r.timestamps) for r in evidence.values()),
    )
    return response_completion(raw, usage, video=evidence)


def _clip(clip: Clip) -> tuple[float, float | None, str, int]:
    start = _number(clip.start)
    if clip.format == "wav":
        try:
            with wave.open(io.BytesIO(clip.data)) as wav:
                duration = wav.getnframes() / wav.getframerate()
                decoded = wav.getnframes() * wav.getnchannels() * 2
        except (wave.Error, EOFError, ZeroDivisionError):
            raise InferenceError("invalid_clip") from None
        fmt = "wav"
    elif (
        clip.format == "m4a" and clip.data[4:8] == b"ftyp" and clip.duration is not None
    ):
        duration = _number(clip.duration)
        decoded = 0
        fmt = "mp4"
    else:
        raise InferenceError("invalid_clip")
    url = f"data:audio/{fmt};base64," + base64.b64encode(clip.data).decode("ascii")
    if duration < 0.0125 or len(url) > 50 * 1024**2:
        raise InferenceError("invalid_clip")
    return start, start + duration, url, decoded


def _encode(
    video: LocalVideo, req: VideoRead, segment: Segment | None
) -> tuple[dict[str, Any] | str, VideoEvidence, int, int]:
    if (
        not segment
        or ("frames" in req.modalities and not segment.frames)
        or ("audio" in req.modalities and video.has_audio and not segment.audio)
        or (not segment.frames and not segment.audio)
    ):
        return (
            "Requested media unavailable. Try a shorter interval.",
            VideoEvidence(req),
            0,
            0,
        )
    stamps = tuple(f.timestamp for f in segment.frames)
    _times(req, stamps)
    data: dict[str, Any] = {}
    size = decoded = 0
    if stamps:
        if "frames" not in req.modalities or stamps[-1] >= video.duration:
            raise InferenceError("unexpected_frame")
        frames = []
        for frame in segment.frames:
            fmt = _format(frame.data)
            if fmt not in ("jpeg", "png") or len(frame.data) > 50 * 1024**2:
                raise InferenceError("invalid_frame")
            if (
                fmt == "png"
                and req.size
                and req.size
                != (
                    int.from_bytes(frame.data[16:20], "big"),
                    int.from_bytes(frame.data[20:24], "big"),
                )
            ):
                raise InferenceError("invalid_frame_size")
            url = f"data:image/{fmt};base64," + base64.b64encode(frame.data).decode(
                "ascii"
            )
            size += len(url)
            frames.append({"timestamp_seconds": frame.timestamp, "image_url": url})
        data["frames"] = frames
    start = end = None
    if clip := segment.audio:
        if (
            not video.has_audio
            or "audio" not in req.modalities
            or clip.start != req.start
        ):
            raise InferenceError("unexpected_audio")
        start, end, url, decoded = _clip(clip)
        if end and end > min(video.duration, req.end) + 0.001:
            raise InferenceError("clip_outside_request")
        size += len(url)
        data["audio"] = {"start_seconds": start, "audio_url": url}
    return data, VideoEvidence(req, stamps, start, end), size, decoded


async def analyze_video(
    provider: Provider | Client,
    video: FileRef | LocalVideo,
    question: str,
    *,
    max_rounds: int = 4,
    max_output_tokens: int = 2048,
) -> Completion:
    """One hosted request, or an explicitly bounded client-side read conversation."""
    if type(max_rounds) != int or max_rounds < 1:
        raise ValueError("Invalid round limit")
    async with service(provider, timeout=180) as client:
        params = video_params(client.provider, video, question, max_output_tokens)
        sdk = client._sdk()
        seen: set[str] = set()
        parts: list[Part] = []
        usage: dict[str, int] | None = None
        size = decoded = 0
        for n in range(max_rounds):
            raw = await client._do(lambda: sdk.responses.create(**params))
            counts = usage_tokens(raw)
            client.usage.update(counts)
            usage = combine_usage(usage, counts)
            await client._authorize_service()
            if isinstance(video, FileRef):
                result = hosted_video(raw, video.id)
                if result.calls:
                    raise InferenceError("invalid_video_call")
                client.usage.update(
                    {k: v for k, v in result.usage.items() if k.startswith("video_")}
                )
                return result
            from .openai import response_completion

            result = response_completion(raw, counts)
            if result.calls:
                raise InferenceError("invalid_video_call")
            if result.finish != "stop":
                return replace(result, usage=usage)
            calls = [
                r
                for r in raw.output
                if r.type in ("video_metadata_call", "video_read_call")
            ]
            if not calls:
                reads = [p for p in parts if isinstance(p, VideoEvidence)]
                usage.update(
                    video_reads=len(reads),
                    video_frames=sum(len(r.timestamps) for r in reads),
                )
                return replace(result, parts=(*parts, *result.parts), usage=usage)
            if n + 1 >= max_rounds:
                break
            params["input"].extend(
                row.model_dump(mode="json", exclude_none=True) for row in raw.output
            )
            for call in calls:
                if (
                    not call.call_id
                    or call.call_id in seen
                    or call.execution != "client"
                    or call.video_id != video.id
                ):
                    raise InferenceError("invalid_video_call")
                seen.add(call.call_id)
                row: dict[str, Any] = {
                    "type": call.type + "_output",
                    "call_id": call.call_id,
                    "execution": "client",
                }
                if call.type == "video_metadata_call":
                    row["output"] = {
                        "duration_seconds": video.duration,
                        "width": video.width,
                        "height": video.height,
                        "source_fps": video.fps,
                        "has_audio": video.has_audio,
                    }
                else:
                    req = _request(call, video.id, "client")
                    await client._authorize_service()
                    media, evidence, added, audio = _encode(
                        video, req, await video.read(req)
                    )
                    parts.append(evidence)
                    client.usage.update(
                        video_reads=1, video_frames=len(evidence.timestamps)
                    )
                    size += added
                    decoded += audio
                    if size >= 512 * 1024**2 or decoded > 64 * 1024**2:
                        raise InferenceError("media_too_large")
                    row.update(output=media, status="completed")
                params["input"].append(row)
        raise InferenceError("video_round_limit", usage=usage)
