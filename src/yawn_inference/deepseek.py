"""DeepSeek's first-party application APIs."""

from __future__ import annotations

import asyncio
import json
import time
import warnings
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from typing_extensions import Self

    from .client import Client
    from .files import Document
    from .search import Hit, Page, Region, SearchResult

import anyio
import httpx

from .capabilities import ModelCapabilities
from .content import safe_url
from .errors import InferenceError
from .usage import usage_tokens

ParseMode = Literal["text_recognition", "rich_layout_recognition"]

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"
PROVIDER = "@deepseek"
REFUSAL = "这条请求未通过内容审核。"
_REFUSAL_MARKER = "content exists risk"
_BAD_REQUEST = 400
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_AUDIO_BYTES = 8 * 1024 * 1024
MAX_TTS_CHARS = 10_000
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
TRANSCRIPT_PREFIX = "〔本轮语音转写〕\n"
_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
_DOCUMENTS = {".pdf", ".doc", ".docx", ".ppt", ".pptx"}
_SCAN_IMAGES = _IMAGES | {".bmp", ".tif", ".tiff"}
_USER_DATA = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".xlsx",
    ".xls",
    ".epub",
    ".mobi",
    ".py",
    ".js",
    ".ts",
    ".html",
    ".css",
    ".xml",
    ".jsonl",
    ".java",
    ".c",
    ".cpp",
    ".go",
    ".rs",
    ".sh",
    ".yaml",
    ".yml",
    ".log",
}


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


class DeepSeekError(InferenceError):
    def __init__(self, code: str, status: int = 502) -> None:
        kind = (
            {
                400: "bad_request",
                401: "auth",
                402: "quota",
                403: "forbidden",
                404: "not_found",
                408: "timeout",
                410: "expired",
                413: "too_large",
                429: "rate_limited",
            }.get(status, "server")
            if code.startswith("upstream_")
            else code
        )
        super().__init__(
            {"upstream_connection": "connection", "upstream_timeout": "timeout"}.get(
                code, kind
            )
        )
        self.code = code
        self.status = status


def file_purpose(filename: str, mode: ParseMode) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in _IMAGES | _USER_DATA:
        return "user_data"
    if suffix in _DOCUMENTS | _SCAN_IMAGES and mode in (
        "text_recognition",
        "rich_layout_recognition",
    ):
        return mode
    raise DeepSeekError("unsupported_file", 400)


def upload_limit(filename: str, purpose: str) -> int:
    suffix = Path(filename).suffix.lower()
    if purpose == "user_data":
        if suffix in _IMAGES:
            return 64 * 1024**2
        if suffix in _USER_DATA:
            return 32 * 1024**2
    elif purpose in {"text_recognition", "rich_layout_recognition"}:
        if suffix in _SCAN_IMAGES:
            return 64 * 1024**2
        if suffix in _DOCUMENTS:
            return MAX_FILE_BYTES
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
        raise DeepSeekError(f"upstream_{status}", status)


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
        base_url: str = BASE_URL,
        transport: httpx.AsyncBaseTransport | None = None,
        proxy: str | None = None,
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
        self._base_url = base_url
        self._transport = transport
        self._proxy = proxy
        self._http: httpx.AsyncClient | None = None

    def _new_http(self) -> httpx.AsyncClient:
        from .clients import new_http

        return new_http(self._base_url, self._key, self._proxy, self._transport)

    def _connect(self) -> None:
        if self._http is None:
            self._http = self._new_http()

    async def __aenter__(self) -> Self:
        self._connect()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def close(self) -> None:
        from .clients import _finish_close

        client, self._http = self._http, None
        if client is not None:
            await _finish_close(client.aclose())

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
                    (
                        nullcontext(self._http)
                        if self._http is not None
                        else self._new_http()
                    ) as client,
                    client.stream(
                        method,
                        path,
                        timeout=httpx.Timeout(timeout_seconds, connect=8),
                        **kwargs,
                    ) as response,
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
                limit = MAX_FILE_BYTES if operation == "ocr" else MAX_RESPONSE_BYTES
                result = json.loads(await self._bytes(response, limit))
            except (UnicodeError, ValueError) as exc:
                raise DeepSeekError("invalid_response") from exc
            if not isinstance(result, dict):
                raise DeepSeekError("invalid_response")
            if "error" in result:
                problem = result["error"]
                if (
                    isinstance(problem, dict)
                    and problem.get("code") == "gateway_timeout_error"
                ):
                    raise DeepSeekError("upstream_timeout", 504)
                raise DeepSeekError("upstream_error")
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
        purpose = file_purpose(filename, mode)
        if not data or len(data) > upload_limit(filename, purpose):
            raise DeepSeekError("invalid_file_size", 413)
        result = await self._upload(filename, data, purpose, 3600, timeout_seconds)
        return result["id"]

    async def _upload(
        self,
        filename: str,
        data: bytes,
        purpose: str,
        ttl: int | None,
        timeout: float = 150,
    ) -> dict[str, Any]:
        fields = {"purpose": purpose}
        if ttl is not None:
            fields.update(
                {
                    "expires_after[anchor]": "created_at",
                    "expires_after[seconds]": str(ttl),
                }
            )
        result = await self._json(
            "files",
            "/files",
            timeout_seconds=timeout,
            data=fields,
            files={"file": (filename, data)},
        )
        file_id = result.get("id")
        if (
            not isinstance(file_id, str)
            or not file_id.startswith("file-")
            or not file_id.replace("-", "").isalnum()
        ):
            raise DeepSeekError("invalid_file_id")
        return result

    async def delete(self, file_id: str) -> None:
        if not file_id.startswith("file-") or not file_id.replace("-", "").isalnum():
            raise DeepSeekError("invalid_file_id")
        result = await self._json(
            "file_delete", f"/files/{file_id}", method="DELETE", timeout_seconds=5
        )
        if result.get("deleted") is not True or result.get("id") != file_id:
            raise DeepSeekError("delete_unconfirmed")

    async def ocr(self, filename: str, data: bytes, mode: ParseMode) -> dict[str, Any]:
        if not data or len(data) > MAX_FILE_BYTES:
            raise DeepSeekError("invalid_file_size", 413)
        if (
            mode not in {"text_recognition", "rich_layout_recognition"}
            or Path(filename).suffix.lower() not in _SCAN_IMAGES | _DOCUMENTS
        ):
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
        from .audio import _validate_recording

        _validate_recording(name, data)
        return await self._json(
            "asr",
            "/v1/tools/asr",
            timeout_seconds=timeout_seconds,
            files={"file": (name, data)},
        )

    async def tts(
        self, text: str, voice: str = "stella", *, timeout_seconds: float = 60
    ) -> bytes:
        from .audio import _deepseek_speech

        return (
            await _deepseek_speech(
                self, text, voice, "wav", True, None, timeout_seconds
            )
        ).data


def _search_hit(row: dict[str, Any]) -> Hit:
    from .content import Artifact, Source, Text
    from .search import Hit, _link

    url = _link(row.get("url"))
    if not url:
        raise InferenceError("invalid_source")
    source = Source(url, row.get("title") or "", row.get("snippet") or "")
    parts: list[Text | Artifact] = []
    content = row.get("content", "")
    if isinstance(content, str):
        if content:
            parts.append(Text(content))
    elif isinstance(content, list):
        for item in content:
            if item.get("type") == "text":
                parts.append(Text(item["text"]))
            elif item.get("type") == "image":
                parts.append(
                    Artifact(
                        "image",
                        "search",
                        source=source,
                        original_url=_link(item.get("img_url")),
                        caption=item.get("img_alt") or "",
                    )
                )
            else:
                raise InferenceError("invalid_search_result")
    else:
        raise InferenceError("invalid_search_result")
    picture = None
    if isinstance(image := row.get("image"), dict):
        picture = Artifact(
            "image",
            "search",
            source=source,
            original_url=_link(image.get("originurl")),
            url=_link(image.get("url")),
            thumbnail=_link(image.get("thumbnail_url")),
            caption=image.get("image_alt") or "",
            expires_at=int(time.time()) + 7 * 86400,
        )
    return Hit(
        source,
        tuple(parts),
        picture,
        row.get("summary") or "",
        row.get("rerank_score"),
        row.get("authority"),
        row.get("date"),
        row.get("site_name"),
    )


def search_body(
    query: str | None,
    image: bytes | str | None,
    images: bool,
    region: Region | None,
    limit: int,
    content: bool,
    question: str | None,
) -> dict[str, Any]:
    from base64 import b64encode
    from dataclasses import asdict

    from .search import _link

    if limit > 50 or (region and image is None):
        raise InferenceError("bad_request")
    kind = (
        "image_to_image" if image is not None else "text_to_image" if images else "text"
    )
    data: dict[str, Any] = {"type": kind, "count": limit, "need_content": content}
    for key, value in (("query", query), ("ori_question", question)):
        if value is not None:
            if not value.strip() or len(value) > 10000:
                raise InferenceError("invalid_query")
            data[key] = value
    if image is not None:
        if isinstance(image, bytes) and 0 < len(image) <= 32 * 1024 * 1024:
            data["image"] = {"base64": b64encode(image).decode("ascii")}
        elif isinstance(image, str) and _link(image):
            data["image"] = {"url": image}
        else:
            raise InferenceError("invalid_image")
        if region:
            data["image"] = {**data["image"], "region": asdict(region)}
    elif query is None:
        raise InferenceError("missing_query")
    return data


def search_result(raw: dict[str, Any], kind: str) -> SearchResult:
    from .search import SearchResult

    if raw.get("type") != kind or not isinstance(raw.get("results"), list):
        raise InferenceError("invalid_search_result")
    usage = {
        "searches" if kind == "text" else "image_searches": int(bool(raw["results"]))
    }
    try:
        hits = tuple(_search_hit(row) for row in raw["results"])
    except InferenceError as exc:
        raise InferenceError(exc.kind, usage=usage) from None
    except (TypeError, KeyError, AttributeError):
        raise InferenceError("invalid_search_result", usage=usage) from None
    return SearchResult(hits, usage)


async def direct_search(client: Client, body: dict[str, Any]) -> SearchResult:
    raw = await client._native()._json("search", "/v1/tools/search", json=body)
    return search_result(raw, body["type"])


async def direct_fetch(client: Client, url: str) -> Page:
    from .content import Source
    from .search import Page

    raw = await client._native()._json("fetch", "/v1/tools/fetch", json={"url": url})
    text = raw.get("content")
    if not isinstance(text, str) or not text.strip():
        raise InferenceError("not_found")
    return Page(Source(url, raw.get("title") or ""), text, {"fetches": 1})


async def recognize(
    client: Client, file: Path | bytes, name: str, purpose: ParseMode
) -> Document:
    from .files import Document, OCRPage, _read

    name, data = await _read(file, name, MAX_FILE_BYTES)
    result = await client._do(lambda: client._native().ocr(name, data, purpose))
    rows = result.get("pages")
    if (
        not isinstance(rows, list)
        or not 0 < len(rows) <= 1000
        or type(result.get("page_count")) is not int
        or result["page_count"] != len(rows)
        or result.get("purpose") != purpose
        or not isinstance(result.get("id"), str)
        or not result["id"]
    ):
        raise InferenceError("invalid_ocr")
    pages = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or "index" not in row
            or "text" not in row
            or row.get("finish_reason")
            not in (
                "length",
                "stop",
            )
        ):
            raise InferenceError("invalid_ocr")
        page = OCRPage(row["index"], row["text"], row["finish_reason"])
        if page.index >= len(rows):
            raise InferenceError("invalid_ocr")
        pages.append(page)
    usage = {
        "ocr_pages": len(rows),
        **{"reference_" + k: v for k, v in usage_tokens(result).items()},
    }
    return Document(result["id"], tuple(pages), purpose, usage)
