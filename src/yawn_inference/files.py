"""Scoped provider files and temporary, explicitly authorized code containers."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .client import Client, Provider, service
from .clients import _finish_close
from .content import Artifact
from .errors import InferenceError
from .hosted import HostedTool

if TYPE_CHECKING:
    from .deepseek import ParseMode

FilePurpose = Literal[
    "user_data", "text_recognition", "rich_layout_recognition", "assistants", "batch"
]


@dataclass(slots=True)
class _Lifetime:
    state: Literal["active", "temporary", "deleted"] = "active"


@dataclass(frozen=True, slots=True)
class FileRef:
    id: str
    provider: Literal["openai", "deepseek"]
    owner: str = field(repr=False)
    name: str = field(default="", repr=False)
    purpose: str = ""
    expires_at: int | None = None
    size: int | None = None
    identity: str = field(default="", repr=False, kw_only=True)
    _life: _Lifetime = field(
        default_factory=_Lifetime, init=False, compare=False, repr=False
    )

    @property
    def state(self) -> Literal["active", "temporary", "deleted"]:
        return self._life.state

    def check(self, provider: Provider) -> None:
        self._check(
            provider.name, provider.owner, provider.identity, provider._official
        )

    def _check(self, provider: str, owner: str, identity: str, official: bool) -> None:
        if not owner or self.owner != owner:
            raise InferenceError("wrong_owner")
        if self.provider != provider or not re.fullmatch(
            r"[a-zA-Z0-9_-]{1,256}", self.id
        ):
            raise InferenceError("invalid_file")
        if self.identity != identity and (self.identity or not official):
            raise InferenceError("wrong_endpoint")
        if self.state == "deleted":
            raise InferenceError("deleted")
        if self.expires_at is not None and time.time() >= self.expires_at:
            raise InferenceError("expired")

    def part(
        self,
        kind: Literal["file", "image", "audio"] = "file",
        *,
        sample_rate: int | None = None,
    ) -> dict[str, Any]:
        """A request part validated against the actual endpoint and owner before sending."""
        return {"type": "input_" + kind, "_file": self, "sample_rate": sample_rate}


@dataclass(frozen=True, slots=True)
class OwnedFile(FileRef):
    """An upload controlled by the caller. A plain borrowed FileRef cannot be deleted."""


@dataclass(slots=True, repr=False)
class CodeInterpreter:
    id: str
    _client: Client
    _active: bool = True

    async def _current(self) -> bool:
        if not self._active:
            return False
        await self._client._authorize_service()
        return self._active

    @property
    def tool(self) -> HostedTool:
        return HostedTool(
            "code_interpreter",
            json.dumps({"container": self.id}),
            self._client.provider.owner,
            self._current,
            _identity=self._client.provider.identity,
        )

    async def download(
        self, file: Artifact, *, owner: str, max_bytes: int = 16 * 1024 * 1024
    ) -> bytes:
        """Fetch just one cited result from this still-active container."""
        self._client.provider.require_owner(owner)
        if not self._active:
            raise InferenceError("expired")
        if (
            file.kind != "file"
            or not file.source
            or file.source.container_id != self.id
            or not file.id
            or file.id != file.source.file_id
        ):
            raise InferenceError("wrong_container")

        async def read() -> bytes:
            files = self._client._sdk().containers.files.content.with_streaming_response
            async with files.retrieve(file.id, container_id=self.id) as response:
                data = bytearray()
                async for chunk in response.iter_bytes():
                    if len(data) + len(chunk) > max_bytes:
                        raise InferenceError("file_too_large")
                    data.extend(chunk)
                return bytes(data)

        return await self._client._do(read, read=True)


@asynccontextmanager
async def code_interpreter(
    provider: Provider | Client, *, files: tuple[FileRef, ...] = ()
) -> AsyncIterator[CodeInterpreter]:
    """Create a network-disabled, owned container. Delete only that container."""
    async with service(provider) as client:
        client.provider.require_owner(client.provider.owner)
        for ref in files:
            ref.check(client.provider)
            if ref.purpose == "batch":
                raise InferenceError("unsupported_file")
        sdk = client._sdk()
        container = await client._do(
            lambda: sdk.containers.create(
                name="yawn",
                file_ids=[f.id for f in files],
                network_policy={"type": "disabled"},
            )
        )
        if not container.id:
            raise InferenceError("missing_container")
        session = CodeInterpreter(container.id, client)
        try:
            yield session
        finally:
            session._active = False
            await _finish_close(
                client._do(lambda: sdk.containers.delete(container.id), cleanup=True)
            )


async def _read(file: bytes | Path, name: str, limit: int) -> tuple[str, bytes]:
    if isinstance(file, Path):
        name = name or file.name
        if (await asyncio.to_thread(file.stat)).st_size > limit:
            raise InferenceError("invalid_file_size")
        file = await asyncio.to_thread(file.read_bytes)
    if not isinstance(file, bytes) or not 0 < len(file) <= limit:
        raise InferenceError("invalid_file_size")
    if (
        not name
        or name in (".", "..")
        or re.search(r"[\x00-\x1f/\\]", name)
        or len(name.encode()) > 512
    ):
        raise InferenceError("invalid_filename")
    return name, file


def _metadata(cls: type[FileRef], p: Provider, result: dict[str, Any]) -> FileRef:
    if p.platform is None:
        raise InferenceError("unsupported_provider")
    ref = cls(
        result.get("id", ""),
        p.platform,
        p.owner,
        result.get("filename", ""),
        result.get("purpose", ""),
        result.get("expires_at"),
        result.get("bytes"),
        identity=p.identity,
    )
    if (
        not isinstance(ref.id, str)
        or (ref.size is not None and (type(ref.size) != int or ref.size < 0))
        or (ref.expires_at is not None and type(ref.expires_at) != int)
    ):
        raise InferenceError("invalid_file")
    ref.check(p)
    return ref


async def upload(
    provider: Provider | Client,
    file: Path | bytes,
    *,
    name: str = "",
    purpose: FilePurpose = "user_data",
    expires_after: int | None = 3600,
) -> OwnedFile:
    """Upload once. Pass None for provider retention (persistent except batch files)."""
    if expires_after is not None and (
        type(expires_after) != int or not 3600 <= expires_after <= 2592000
    ):
        raise InferenceError("invalid_expiration")
    async with service(provider) as client:
        p = client.provider
        p.require_owner(p.owner)
        if not p.platform:
            raise InferenceError("unsupported_provider")
        await client._authorize_service()
        if p.platform == "deepseek":
            from .deepseek import upload_limit

            if isinstance(file, Path) and not name:
                name = file.name
            limit = upload_limit(name, purpose)
        else:
            limit = (200 if purpose == "batch" else 512) * 1024**2
        name, data = await _read(file, name, limit)
        if p.platform == "deepseek":
            result = await client._do(
                lambda: client._native()._upload(name, data, purpose, expires_after)
            )
        else:
            if purpose not in ("user_data", "assistants", "batch") or (
                purpose == "batch" and not name.lower().endswith(".jsonl")
            ):
                raise InferenceError("unsupported_file")
            sdk = client._sdk()
            from openai import omit

            remote = await client._do(
                lambda: sdk.files.create(
                    file=(name, data),
                    purpose=purpose,
                    expires_after={"anchor": "created_at", "seconds": expires_after}
                    if expires_after is not None
                    else omit,
                )
            )
            result = remote.model_dump()
        ref = _metadata(OwnedFile, p, result)
        assert isinstance(ref, OwnedFile)
        return ref


async def file_info(provider: Provider | Client, file: FileRef) -> FileRef:
    async with service(provider) as client:
        p = client.provider
        file.check(p)
        if p.platform == "deepseek":
            result = await client._do(
                lambda: client._native()._json(
                    "file_info", f"/files/{file.id}", method="GET"
                ),
                read=True,
            )
        else:
            result = (
                await client._do(
                    lambda: client._sdk().files.retrieve(file.id), read=True
                )
            ).model_dump()
        if result.get("id") != file.id:
            raise InferenceError("wrong_file")
        info = _metadata(FileRef, p, result)
        # A metadata refresh borrows the same lifetime, never the deletion right.
        object.__setattr__(info, "_life", file._life)
        return info


async def _delete(client: Client, file: FileRef, *, cleanup: bool = False) -> None:
    if not isinstance(file, OwnedFile):
        raise InferenceError("borrowed_file")
    client.provider.require_owner(file.owner)
    if file.state == "deleted":
        return
    file.check(client.provider)
    if client.provider.platform == "deepseek":
        await client._do(lambda: client._native().delete(file.id), cleanup=cleanup)
    else:
        result = await client._do(
            lambda: client._sdk().files.delete(file.id), cleanup=cleanup
        )
        if result.deleted is not True or result.id != file.id:
            raise InferenceError("delete_unconfirmed")
    file._life.state = "deleted"


async def delete_file(provider: Provider | Client, file: FileRef) -> None:
    """Remove an owned upload, never a borrowed reference or metadata lookup."""
    async with service(provider) as client:
        await _delete(client, file)


@asynccontextmanager
async def temporary_file(
    provider: Provider | Client,
    file: Path | bytes,
    *,
    name: str = "",
    purpose: FilePurpose = "user_data",
) -> AsyncIterator[FileRef]:
    """Reuse the same upload in the block and await all readers before leaving."""
    async with service(provider) as client:
        ref = await upload(client, file, name=name, purpose=purpose)
        ref._life.state = "temporary"
        try:
            yield ref
        finally:
            if not ref.expires_at or time.time() < ref.expires_at:
                await _finish_close(_delete(client, ref, cleanup=True))


@dataclass(frozen=True, slots=True)
class OCRPage:
    index: int
    text: str = field(repr=False)
    finish_reason: Literal["length", "stop"] | None = None
    format: Literal["text", "markdown"] = field(default="text", kw_only=True)
    confidence: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if (
            type(self.index) is not int
            or self.index < 0
            or not isinstance(self.text, str)
            or self.finish_reason not in (None, "stop", "length")
            or self.format not in ("text", "markdown")
            or self.confidence is not None
            and (
                type(self.confidence) not in (int, float)
                or not 0 <= self.confidence <= 1
            )
        ):
            raise InferenceError("invalid_ocr")

    @property
    def truncated(self) -> bool | None:
        return None if self.finish_reason is None else self.finish_reason == "length"


@dataclass(frozen=True, slots=True)
class Document:
    id: str | None
    pages: tuple[OCRPage, ...]
    purpose: ParseMode | None
    usage: dict[str, int]

    def __post_init__(self) -> None:
        if (
            not self.pages
            or not all(isinstance(p, OCRPage) for p in self.pages)
            or len({p.index for p in self.pages}) != len(self.pages)
        ):
            raise InferenceError("invalid_ocr")
        object.__setattr__(
            self, "pages", tuple(sorted(self.pages, key=lambda p: p.index))
        )


async def ocr(
    provider: Provider | Client,
    file: Path | bytes,
    *,
    name: str = "",
    purpose: ParseMode = "text_recognition",
    model: str | None = None,
    pages: tuple[int, ...] | None = None,
) -> Document:
    """Recognize an explicit local input, preserving original zero-based page indices."""
    async with service(provider, timeout=180) as client:
        reader = client.provider.ocr
        if reader is None:
            raise InferenceError("unsupported_ocr")
        if (
            reader != "mistral"
            and (model is not None or pages is not None)
            or reader != "deepseek"
            and purpose != "text_recognition"
        ):
            raise InferenceError("unsupported_ocr_options")
        await client._authorize_service()
        if reader == "deepseek":
            from .deepseek import recognize

            doc = await recognize(client, file, name, purpose)
        elif reader == "mistral":
            from .mistral import recognize

            doc = await recognize(client, file, name, model, pages)
        else:
            name, data = await _read(file, name, 100 * 1024**2)
            result = await client._do(lambda: reader(client._http(), name, data))
            doc = Document(None, tuple(result), None, {})
        await client._deliver(doc.usage)
        return doc
