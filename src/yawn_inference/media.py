"""Encode the media actually supplied by the caller. Never resolve a URL or path."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from . import chat
from .capabilities import ModelCapabilities
from .errors import InferenceError
from .files import FileRef
from .model import Request

_MIME = {
    "wav": "wav",
    "mp3": "mpeg",
    "m4a": "mp4",
    "webm": "webm",
    "ogg": "ogg",
    "pcm": "pcm",
}


def _audio(part: dict[str, Any], ref: FileRef | None) -> tuple[dict[str, Any], int]:
    out: dict[str, Any] = {"type": "input_audio"}
    size = 0
    rate = (part.get("format") or {}).get("sample_rate")
    if ref is not None or "file_id" in part:
        if "audio_url" in part or "input_audio" in part:
            raise InferenceError("invalid_audio")
        out["file_id"] = ref.id if ref else part["file_id"]
        if ref:
            rate = part.get("sample_rate")
            size = ref.size or 0
            if size > 100 * 1024**2:
                raise InferenceError("audio_too_large")
            ext = Path(ref.name).suffix.lower()[1:]
            if ext and ext not in _MIME:
                raise InferenceError("invalid_audio")
            pcm = ext == "pcm" or (not ext and rate is not None)
        else:
            pcm = (part.get("format") or {}).get("type") == "audio/pcm"
    else:
        url = part.get("audio_url", "")
        if "input_audio" in part:
            obj = part["input_audio"]
            mime = _MIME.get(obj.get("format"))
            if not mime or url:
                raise InferenceError("invalid_audio")
            url = f"data:audio/{mime};base64," + obj["data"]
            rate = obj.get("sample_rate")
        if not isinstance(url, str) or not url or len(url) > 50 * 1024**2:
            raise InferenceError("invalid_audio")
        header, _, payload = url.partition(",")
        if not payload or header not in {
            f"data:audio/{m};base64" for m in _MIME.values()
        }:
            raise InferenceError("invalid_audio")
        try:
            size = len(base64.b64decode(payload, validate=True))
        except ValueError:
            raise InferenceError("invalid_audio") from None
        pcm = header == "data:audio/pcm;base64"
        out["audio_url"] = url
    if pcm:
        if (
            type(rate) != int
            or not 8000 <= rate <= 48000
            or size % 2
            or size > 2 * rate * 1200
        ):
            raise InferenceError("invalid_pcm")
        out["format"] = {"type": "audio/pcm", "sample_rate": rate}
    elif rate is not None:
        raise InferenceError("invalid_audio")
    # Compressed duration and aggregate decoded size remain provider checks.
    return out, size if pcm else 0


def media_messages(
    request: Request,
    caps: ModelCapabilities,
    responses: bool,
    identity: str,
    official: bool,
) -> list[dict[str, Any]]:
    rows = [chat.message(m) for m in request.messages]
    decoded = files = 0
    for index, msg in enumerate(rows):
        if not isinstance(msg.get("content"), list):
            continue
        parts = []
        role = msg["role"]
        for part in msg["content"]:
            kind = part.get("type")
            ref = part.get("_file")
            if (
                ref is None
                and identity
                and not official
                and (
                    "file_id" in part
                    or isinstance(part.get("file"), dict)
                    and "file_id" in part["file"]
                )
            ):
                raise InferenceError("unbound_file")
            if ref is not None:
                if not isinstance(ref, FileRef):
                    raise InferenceError("invalid_file")
                if caps.protocol is None:
                    raise InferenceError("wrong_endpoint")
                ref._check(caps.protocol, request.owner, identity, official)
                if ref.purpose == "batch":
                    raise InferenceError("unsupported_file")
            if (
                kind not in ("text", "input_text", "output_text")
                and role == "tool"
                and not responses
            ):
                raise InferenceError("unsupported_media_role")
            if kind == "input_audio":
                if (
                    role not in ("user", "tool")
                    or (responses and not caps.audio_input)
                    or (
                        not responses
                        and (
                            ref
                            or "input_audio" not in part
                            or caps.audio_input is False
                            or (
                                caps.protocol == "openai"
                                and (
                                    not caps.audio_input
                                    or part["input_audio"].get("format")
                                    not in ("wav", "mp3")
                                )
                            )
                        )
                    )
                ):
                    raise InferenceError("unsupported_modality")
                if responses:
                    part, size = _audio(part, ref)
                    decoded += size
                    if decoded > 64 * 1024**2:
                        raise InferenceError("audio_too_large")
            elif kind in ("file", "input_file"):
                if (
                    caps.file_input is False
                    or role not in ("user", "tool")
                    or (role == "tool" and caps.protocol != "openai")
                ):
                    raise InferenceError("unsupported_modality")
                if ref:
                    if caps.protocol == "openai":
                        files += ref.size or 0
                        if files >= 50 * 1024**2:
                            raise InferenceError("file_too_large")
                    part = {"type": "file", "file": {"file_id": ref.id}}
            elif kind in ("image_url", "input_image"):
                if caps.image_input is False or role not in ("user", "tool"):
                    raise InferenceError("unsupported_modality")
                if ref:
                    if responses:
                        part = {"type": "input_image", "file_id": ref.id}
                    elif caps.protocol == "deepseek":
                        part = {"type": "file", "file_id": ref.id}
                    else:
                        raise InferenceError("unsupported_modality")
            elif ref is not None or kind in ("input_video", "input_video_reference"):
                raise InferenceError("unsupported_modality")
            parts.append(part)
        rows[index] = {**msg, "content": parts}
    return rows
