"""DeepSeek's first-party application APIs."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import warnings
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import anyio
import httpx

from .capabilities import ModelCapabilities
from .errors import InferenceError
from .usage import usage_tokens

logger = logging.getLogger(__name__)
ParseMode = Literal["text_recognition", "rich_layout_recognition"]

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"
PROVIDER = "@deepseek"
REFUSAL = "这条请求未通过内容审核。"
_REFUSAL_MARKER = "content exists risk"
_BAD_REQUEST = 400
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_AUDIO_BYTES = 8 * 1024 * 1024
MAX_TTS_CHARS = 2_000
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_MIN_WAV_HEADER = 44
TRANSCRIPT_PREFIX = "〔本轮语音转写〕\n"
_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
_DOCUMENTS = {".pdf", ".doc", ".docx", ".ppt", ".pptx", ".bmp", ".tif", ".tiff"}
_USER_DATA = {".txt", ".md", ".csv", ".json", ".xlsx", ".xls", ".epub", ".mobi"}


_EFFORT = {
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "high",
    "max": "max",
    "ultra": "max",
    "none": "none",
}


def configure_generation(
    params: dict[str, Any], capabilities: ModelCapabilities, *, responses: bool
) -> None:
    """Normalize only the first-party Chat/Responses request, never the source."""
    extra = dict(params.pop("extra_body", None) or {})
    thinking = extra.pop("thinking", None) or {}
    mode = thinking.get("type")
    effort = extra.pop("reasoning_effort", params.pop("reasoning_effort", None))
    if mode not in {None, "enabled", "disabled"} or (effort and effort not in _EFFORT):
        raise InferenceError("bad_request")
    choice = params.get("tool_choice")
    # Chat rejects forced calls while thinking. Keep the full authorized tool prefix.
    forced = not responses and (choice == "required" or isinstance(choice, dict))
    enabled = not forced and (mode == "enabled" or (mode is None and effort != "none"))
    if enabled:
        if effort and effort != "none":
            params["reasoning_effort"] = _EFFORT[effort]
        ignored = {"temperature", "presence_penalty", "frequency_penalty"}.intersection(
            extra
        )
        if "temperature" in params:
            ignored.add("temperature")
            del params["temperature"]
        if ignored:
            warnings.warn(
                "DeepSeek thinking mode omitted " + ", ".join(sorted(ignored)),
                stacklevel=2,
            )
            for key in ignored:
                extra.pop(key, None)
    elif responses:
        params["reasoning_effort"] = "none"
    if not enabled and (mode == "enabled" or effort not in (None, "none")):
        warnings.warn(
            "DeepSeek disabled reasoning for a forced Chat tool or explicit thinking='disabled'.",
            stacklevel=2,
        )
    if not responses and (mode or forced or effort == "none"):
        extra["thinking"] = {"type": "enabled" if enabled else "disabled"}
    if "top_p" in extra:
        requested = extra["top_p"]
        if capabilities.thinking_top_p and enabled:
            extra["top_p"] = max(0.95, extra["top_p"])
        elif capabilities.thinking_top_p or enabled:
            extra.pop("top_p")
        if extra.get("top_p") != requested:
            warnings.warn(
                "DeepSeek adjusted or omitted top_p for this model and thinking mode.",
                stacklevel=2,
            )
    if extra:
        params["extra_body"] = extra
    limit = params.get("max_tokens")
    if (
        limit is not None
        and capabilities.max_output_tokens is not None
        and not 1 <= limit <= capabilities.max_output_tokens
    ):
        raise InferenceError("bad_request")
    fmt = params.get("response_format")
    if not responses and fmt and fmt["type"] not in {"text", "json_object"}:
        raise InferenceError("unsupported_format")
    for index, message in enumerate(params["messages"]):
        if not params.get("tools") and "reasoning_content" in message:
            message = dict(message)
            del message["reasoning_content"]
            params["messages"][index] = message
        content = message.get("content")
        if not isinstance(content, list):
            continue
        parts = []
        for part in content:
            kind = part.get("type")
            if kind == "input_audio" or (
                kind in {"image_url", "input_image"} and not capabilities.image_input
            ):
                raise InferenceError("unsupported_modality")
            if kind == "file":
                data = part.get("file", part)
                if not capabilities.file_input:
                    raise InferenceError("unsupported_modality")
                if responses and not data.get("file_id"):
                    inline = data.get("file_data")
                    if not isinstance(inline, str) or not inline.startswith(
                        "data:image/"
                    ):
                        raise InferenceError("unsupported_modality")
                    part = {"type": "image_url", "image_url": {"url": inline}}
                elif not responses and "file" in part:
                    part = {"type": "file", **data}
            parts.append(part)
        params["messages"][index] = {**message, "content": parts}


class DeepSeekError(Exception):
    def __init__(self, code: str, status: int = 502) -> None:
        super().__init__(code)
        self.code = code
        self.status = status


def file_purpose(filename: str, mode: ParseMode) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in _IMAGES | _USER_DATA:
        return "user_data"
    if suffix in _DOCUMENTS:
        return mode
    raise DeepSeekError("unsupported_file", 400)


def image_reference(file_id: str, *, responses: bool) -> dict[str, str]:
    return {"type": "input_image" if responses else "file", "file_id": file_id}


async def upload_image(
    client: Any, file: Path | tuple[str, bytes, str], lifetime: int
) -> Any:
    """Use a borrowed SDK client for authorized, reusable images only."""
    ttl = min(max(int(lifetime), 3600), 2_592_000)
    if getattr(client, "max_retries", 0):
        client = client.with_options(max_retries=0)
    with anyio.fail_after(35):
        created = await client.files.create(
            file=file,
            purpose="user_data",
            expires_after={"anchor": "created_at", "seconds": ttl},
        )
    if not getattr(created, "id", None):
        raise DeepSeekError("invalid_file_id")
    return created


async def delete_image(client: Any, file_id: str) -> bool:
    with anyio.fail_after(5):
        result = await client.files.delete(file_id)
    return getattr(result, "deleted", None) is not False


def safe_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        url = urlsplit(value)
        return (
            url.scheme in {"http", "https"}
            and bool(url.hostname)
            and url.username is None
        )
    except ValueError:
        return False


@dataclass(slots=True)
class ChatResult:
    message: dict[str, Any] = field(
        default_factory=lambda: {"role": "assistant", "content": ""}
    )
    usage: dict[str, Any] = field(default_factory=dict)
    title: str = ""
    finish_reason: str = ""
    _reasoning: list[str] = field(default_factory=list)
    _content: list[str] = field(default_factory=list)

    def apply(self, frame: dict[str, Any]) -> None:
        if frame.get("error"):
            raise DeepSeekError("upstream_error")
        if isinstance(frame.get("usage"), dict):
            self.usage = frame["usage"]
        for choice in frame.get("choices", []):
            delta = choice.get("delta") or {}
            self._content.append(delta.get("content") or "")
            if delta.get("reasoning_content") is not None:
                self._reasoning.append(delta["reasoning_content"])
            if (choice.get("server_tool_event") or {}).get(
                "type"
            ) == "step_reasoning_done":
                self._reasoning.clear()
            if delta.get("refusal"):
                self.finish_reason = "content_filter"
            if choice.get("finish_reason") and self.finish_reason != "content_filter":
                self.finish_reason = choice["finish_reason"]
                self.title = delta.get("title") or ""
                for key in ("server_tool_calls", "annotations"):
                    if key in delta:
                        self.message[key] = delta[key]

    def finish(self) -> None:
        if self.finish_reason == "content_filter":
            self.message = {"role": "assistant", "content": REFUSAL}
            self.title = ""
        elif self.finish_reason in {"stop", "length"}:
            self.message["content"] = "".join(self._content)
            if self._reasoning:
                self.message["reasoning_content"] = "".join(self._reasoning)
        else:
            raise DeepSeekError("stream_interrupted")

    def public(self) -> dict[str, Any]:
        citations = []
        for annotation in self.message.get("annotations") or []:
            citation = annotation.get("url_citation") or {}
            url = citation.get("url")
            if safe_url(url):
                citations.append({"url": url, "title": citation.get("title") or url})
        usage = usage_tokens({"usage": self.usage})
        tools = self.usage.get("server_tool_use") or {}
        usage.update(
            {
                key: tools[key]
                for key in ("tool_search", "tool_fetch", "tool_image_search")
                if isinstance(tools.get(key), int)
            }
        )
        return {
            "text": self.message["content"],
            "citations": citations,
            "usage": usage,
            "title": self.title,
            "refused": self.finish_reason == "content_filter",
            "truncated": self.finish_reason == "length",
        }


def is_input_refusal(status: int | None, detail: str) -> bool:
    return status == _BAD_REQUEST and _REFUSAL_MARKER in detail.casefold()


async def _check_status(response: httpx.Response) -> None:
    if not response.is_success:
        status = response.status_code
        if status == _BAD_REQUEST:
            async for chunk in response.aiter_bytes(chunk_size=8192):
                if is_input_refusal(status, chunk.decode("utf-8", errors="replace")):
                    raise DeepSeekError("content_filter", _BAD_REQUEST)
                break
        raise DeepSeekError(
            f"upstream_{status}", status if status in {400, 413, 429} else 502
        )


def asr_audio_filename(data: bytes) -> str | None:
    """Return the upload name for the original ASR input formats."""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "speech.wav"
    if data[:4] == b"OggS" and b"OpusHead" in data[:128]:
        return "speech.ogg"
    return None


class DeepSeekClient:
    def __init__(
        self,
        key: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        slots: asyncio.Semaphore | None = None,
        on_request: Callable[[str, str, float], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
        on_usage: Callable[[str, object], None] | None = None,
    ) -> None:
        self._slots = slots or asyncio.Semaphore(4)
        self._on_request = on_request
        self._on_error = on_error
        self._on_usage = on_usage
        self._key = key
        self._transport = transport

    @asynccontextmanager
    async def _response(
        self,
        operation: str,
        path: str,
        *,
        method: str = "POST",
        timeout_seconds: float = 60,
        **kwargs: Any,
    ) -> AsyncIterator[httpx.Response]:
        start = time.monotonic()
        outcome = "error"
        try:
            with anyio.fail_after(timeout_seconds):
                async with (
                    self._slots,
                    httpx.AsyncClient(
                        base_url=BASE_URL,
                        headers={"Authorization": f"Bearer {self._key}"},
                        timeout=httpx.Timeout(timeout_seconds, connect=8),
                        follow_redirects=False,
                        transport=self._transport,
                    ) as client,
                    client.stream(method, path, **kwargs) as response,
                ):
                    await _check_status(response)
                    yield response
                    outcome = "success"
        except DeepSeekError as exc:
            if self._on_error:
                self._on_error("deepseek", exc.code)
            raise
        except (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException) as exc:
            outcome = "timeout"
            if self._on_error:
                self._on_error("deepseek", "upstream_timeout")
            raise DeepSeekError("upstream_timeout", 504) from exc
        except httpx.HTTPError as exc:
            if self._on_error:
                self._on_error("deepseek", "upstream_connection")
            raise DeepSeekError("upstream_connection") from exc
        finally:
            if self._on_request:
                self._on_request(
                    f"deepseek_{operation}", outcome, time.monotonic() - start
                )

    @staticmethod
    async def _bytes(response: httpx.Response, limit: int) -> bytes:
        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > limit:
                raise DeepSeekError("response_too_large")
            body.extend(chunk)
        return bytes(body)

    async def _json(self, operation: str, path: str, **kwargs: Any) -> dict[str, Any]:
        async with self._response(operation, path, **kwargs) as response:
            try:
                result = json.loads(await self._bytes(response, MAX_RESPONSE_BYTES))
            except (UnicodeError, ValueError) as exc:
                raise DeepSeekError("invalid_response") from exc
            if not isinstance(result, dict):
                raise DeepSeekError("invalid_response")
            return result

    async def chat(self, body: dict[str, Any]) -> ChatResult:
        result = ChatResult()
        async with self._response(
            "chat",
            "/chat/completions",
            timeout_seconds=150,
            json={
                **body,
                "model": MODEL,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            headers={"Accept": "text/event-stream"},
        ) as response:
            received = 0
            async for line in response.aiter_lines():
                received += len(line)
                if received > MAX_RESPONSE_BYTES:
                    raise DeepSeekError("response_too_large")
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    if self._on_usage:
                        self._on_usage("deepseek_chat", {"usage": result.usage})
                    result.finish()
                    return result
                try:
                    result.apply(json.loads(payload))
                except (ValueError, AttributeError, TypeError) as exc:
                    raise DeepSeekError("invalid_response") from exc
            raise DeepSeekError("stream_interrupted")

    async def upload(
        self,
        filename: str,
        data: bytes,
        mode: ParseMode,
        *,
        timeout_seconds: float = 150,
    ) -> str:
        if not data or len(data) > MAX_FILE_BYTES:
            raise DeepSeekError("invalid_file_size", 413)
        purpose = file_purpose(filename, mode)
        result = await self._json(
            "files",
            "/files",
            timeout_seconds=timeout_seconds,
            data={
                "purpose": purpose,
                "expires_after[anchor]": "created_at",
                "expires_after[seconds]": "3600",
            },
            files={"file": (filename, data)},
        )
        file_id = result.get("id")
        if (
            not isinstance(file_id, str)
            or not file_id.startswith("file-")
            or not file_id.replace("-", "").isalnum()
        ):
            raise DeepSeekError("invalid_file_id")
        return file_id

    async def delete(self, file_id: str) -> None:
        try:
            await self._json(
                "file_delete", f"/files/{file_id}", method="DELETE", timeout_seconds=5
            )
        except DeepSeekError as exc:
            logger.debug("DeepSeek 临时文件清理结果 %s", exc.code)

    async def ocr(self, filename: str, data: bytes, mode: ParseMode) -> dict[str, Any]:
        if not data or len(data) > MAX_FILE_BYTES:
            raise DeepSeekError("invalid_file_size", 413)
        if Path(filename).suffix.lower() not in _IMAGES | _DOCUMENTS:
            raise DeepSeekError("unsupported_file", 400)
        return await self._json(
            "ocr",
            "/v1/tools/ocr",
            timeout_seconds=180,
            data={"purpose": mode},
            files={"file": (filename, data)},
        )

    async def asr(self, data: bytes, *, timeout_seconds: float = 60) -> dict[str, Any]:
        if not data or len(data) > MAX_AUDIO_BYTES:
            raise DeepSeekError("invalid_audio_size", 413)
        if (name := asr_audio_filename(data)) is None:
            raise DeepSeekError("unsupported_audio", 400)
        return await self._json(
            "asr",
            "/v1/tools/asr",
            timeout_seconds=timeout_seconds,
            files={"file": (name, data)},
        )

    async def tts(
        self, text: str, voice: str = "stella", *, timeout_seconds: float = 60
    ) -> bytes:
        if (
            not text.strip()
            or len(text) > MAX_TTS_CHARS
            or voice not in {"stella", "tide"}
        ):
            raise DeepSeekError("invalid_tts_input", 400)
        async with self._response(
            "tts",
            "/v1/tools/tts",
            timeout_seconds=timeout_seconds,
            json={
                "text": text,
                "voice_id": voice,
                "format": "wav",
                "filter_markdown": True,
            },
        ) as response:
            data = await self._bytes(response, MAX_AUDIO_BYTES)
            if (
                len(data) < _MIN_WAV_HEADER
                or data[:4] != b"RIFF"
                or data[8:12] != b"WAVE"
            ):
                raise DeepSeekError("invalid_audio_response")
            size = int.from_bytes(data[4:8], "little")
            if size not in {0, 0xFFFFFFFF} and size + 8 > len(data):
                raise DeepSeekError("audio_interrupted")
            return data
