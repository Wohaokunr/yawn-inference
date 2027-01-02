"""Embeddings and access to a single, host-authorized OpenAI vector store."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

from .client import Client, Provider, service
from .clients import _finish_close
from .content import Source, Text
from .errors import InferenceError
from .files import FileRef
from .hosted import HostedTool
from .search import Hit, SearchResult
from .usage import usage_tokens


@dataclass(frozen=True, slots=True)
class Embeddings:
    model: str
    dimensions: int
    purpose: str
    vectors: tuple[tuple[float, ...], ...] = field(repr=False)
    usage: dict[str, int]


async def embed(
    provider: Provider | Client,
    texts: str | Sequence[str],
    *,
    model: Literal[
        "text-embedding-3-small", "text-embedding-3-large"
    ] = "text-embedding-3-small",
    dimensions: int | None = None,
    purpose: str = "search",
) -> Embeddings:
    """One vector per input in original order. Purpose is local metadata only."""
    rows = [texts] if isinstance(texts, str) else list(texts)
    maximum = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}.get(
        model, 0
    )
    size = maximum if dimensions is None else dimensions
    if (
        type(size) != int
        or not 1 <= size <= maximum
        or not purpose.strip()
        or not 1 <= len(rows) <= 2048
        or any(not isinstance(t, str) or not t.strip() for t in rows)
    ):
        raise InferenceError("invalid_embedding_input")
    async with service(provider) as client:
        sdk = client._sdk()
        data = await client._do(
            lambda: sdk.embeddings.create(
                input=rows, model=model, encoding_format="float", dimensions=size
            )
        )
        usage = usage_tokens(data)
        client.usage.update(usage)
        if data.model != model or not data.data or len(data.data) != len(rows):
            raise InferenceError("invalid_embeddings", usage=usage)
        ordered: dict[int, tuple[float, ...]] = {}
        for item in data.data:
            idx = item.index
            vector = item.embedding
            if (
                type(idx) != int
                or idx in ordered
                or not 0 <= idx < len(rows)
                or not isinstance(vector, list)
                or len(vector) != size
                or any(
                    type(x) not in (int, float) or not math.isfinite(x) for x in vector
                )
            ):
                raise InferenceError("invalid_embeddings", usage=usage)
            ordered[idx] = tuple(vector)
        return Embeddings(
            model, size, purpose, tuple(ordered[n] for n in range(len(rows))), usage
        )


Value = str | float | bool
_Grants = dict[str, tuple[FileRef, dict[str, Value]]]


@dataclass(frozen=True, slots=True)
class StoreRef:
    id: str
    owner: str = field(repr=False)
    identity: str = field(default="", repr=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class IndexStatus:
    file: FileRef
    status: Literal["in_progress", "completed", "cancelled", "failed"]
    error: str = ""


def _attributes(attrs: Mapping[str, Value] | None) -> dict[str, Value]:
    values = dict(attrs or {})
    if (
        len(values) > 15
        or "yawn_file_id" in values
        or any(
            not 1 <= len(k) <= 64
            or not isinstance(v, (str, float, int, bool))
            or (isinstance(v, str) and len(v) > 512)
            or (isinstance(v, float) and not math.isfinite(v))
            for k, v in values.items()
        )
    ):
        raise InferenceError("invalid_attributes")
    return values


class Knowledge:
    """Use an existing store with a borrowed Client. Only checked files are visible."""

    def __init__(self, client: Client, store: StoreRef) -> None:
        client.provider.require_owner(store.owner)
        client.provider._check_identity(store.identity)
        if client.provider.platform != "openai" or not re.fullmatch(
            r"vs_[A-Za-z0-9_-]+", store.id
        ):
            raise InferenceError("invalid_store")
        self._client = client
        self._store = store
        self._files: _Grants = {}
        self._active = True

    @property
    def store(self) -> StoreRef:
        return self._store

    def _check(self, file: FileRef) -> None:
        if not self._active:
            raise InferenceError("expired")
        file.check(self._client.provider)
        if file.purpose == "batch":
            raise InferenceError("unsupported_file")

    def _record(self, file: FileRef, row: Any) -> IndexStatus:
        if (
            row.id != file.id
            or row.vector_store_id != self.store.id
            or row.status not in ("in_progress", "completed", "cancelled", "failed")
        ):
            raise InferenceError("invalid_index_status")
        self._files.pop(file.id, None)
        if row.status == "completed":
            if (row.attributes or {}).get("yawn_file_id") != file.id:
                raise InferenceError("unscoped_index")
            self._files[file.id] = (file, dict(row.attributes))
        return IndexStatus(
            file, row.status, row.last_error.code if row.last_error else ""
        )

    async def add(
        self, file: FileRef, *, attributes: Mapping[str, Value] | None = None
    ) -> IndexStatus:
        """Start indexing. A failed or pending file does not enter the search filter."""
        self._check(file)
        attrs = _attributes(attributes)
        attrs["yawn_file_id"] = file.id
        client = self._client
        row = await client._do(
            lambda: client._sdk().vector_stores.files.create(
                self.store.id, file_id=file.id, attributes=attrs
            )
        )
        return self._record(file, row)

    async def status(self, file: FileRef) -> IndexStatus:
        """Refresh an explicit file grant, including after process restart."""
        self._check(file)
        client = self._client
        self._files.pop(file.id, None)
        row = await client._do(
            lambda: client._sdk().vector_stores.files.retrieve(
                file.id, vector_store_id=self.store.id
            ),
            read=True,
        )
        return self._record(file, row)

    async def wait(self, file: FileRef, *, timeout: float = 60.0) -> IndexStatus:
        from anyio import fail_after

        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("Invalid timeout")
        delay = 0.5
        try:
            with fail_after(timeout):
                while (result := await self.status(file)).status == "in_progress":
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 5)
                return result
        except TimeoutError:
            raise InferenceError("wait_timeout") from None

    async def remove(self, file: FileRef) -> None:
        """Unlink only from this store. Invalidate local grants before the request."""
        self._check(file)
        client = self._client
        self._files.pop(file.id, None)
        result = await client._do(
            lambda: client._sdk().vector_stores.files.delete(
                file.id, vector_store_id=self.store.id
            )
        )
        if result.deleted is not True or result.id != file.id:
            raise InferenceError("delete_unconfirmed")

    def _grant(
        self, limit: int, where: Mapping[str, Value] | None
    ) -> tuple[dict[str, Any], _Grants]:
        if type(limit) != int or not 1 <= limit <= 50:
            raise InferenceError("invalid_limit")
        filters_by_key = _attributes(where)
        # Freeze the selected records. A later refresh cannot widen a previously issued grant.
        files = {
            key: entry
            for key, entry in self._files.items()
            if all(
                entry[1].get(k) == v
                and isinstance(entry[1][k], bool) == isinstance(v, bool)
                for k, v in filters_by_key.items()
            )
        }
        if not files:
            raise InferenceError("no_indexed_files")
        for ref, _ in files.values():
            self._check(ref)
        group = {"type": "in", "key": "yawn_file_id", "value": sorted(files)}
        filters = [
            group,
            *(
                {"type": "eq", "key": k, "value": v}
                for k, v in sorted(filters_by_key.items())
            ),
        ]
        return {
            "max_num_results": limit,
            "filters": group
            if len(filters) == 1
            else {"type": "and", "filters": filters},
        }, files

    async def _current(self, files: _Grants) -> bool:
        await self._client._authorize_service()
        if not self._active:
            return False
        for key, entry in files.items():
            if self._files.get(key) is not entry:
                return False
            self._check(entry[0])
        return True

    def file_search(
        self, *, limit: int = 5, where: Mapping[str, Value] | None = None
    ) -> HostedTool:
        """Bind one immutable index selection to a Responses tool."""
        settings, files = self._grant(limit, where)
        settings["vector_store_ids"] = [self.store.id]
        return HostedTool(
            "file_search",
            json.dumps(settings),
            self.store.owner,
            lambda: self._current(files),
            _files=frozenset(files),
            _identity=self._client.provider.identity,
        )

    async def search(
        self, query: str, *, limit: int = 5, where: Mapping[str, Value] | None = None
    ) -> SearchResult:
        """One direct retrieval request, without model generation."""
        if not query.strip():
            raise InferenceError("empty_query")
        settings, files = self._grant(limit, where)
        client = self._client

        async def send() -> Any:
            if not await self._current(files):
                raise InferenceError("revoked")
            return await client._sdk().vector_stores.search(
                self.store.id, query=query, **settings
            )

        page = await client._do(send)
        client.usage["file_searches"] += 1
        if not await self._current(files):
            raise InferenceError("revoked")
        if len(page.data) > limit or any(r.file_id not in files for r in page.data):
            raise InferenceError("invalid_search_scope")
        hits = tuple(
            Hit(
                Source(title=r.filename, file_id=r.file_id),
                tuple(Text(chunk.text) for chunk in r.content),
                score=r.score,
            )
            for r in page.data
        )
        return SearchResult(hits, {"file_searches": 1})


@asynccontextmanager
async def temporary_store(provider: Provider | Client) -> AsyncIterator[Knowledge]:
    """Create a temporary store with a one-day fallback expiry. Source files are borrowed."""
    async with service(provider) as client:
        p = client.provider
        p.require_owner(p.owner)
        stores = client._sdk().vector_stores
        row = await client._do(
            lambda: stores.create(
                name="yawn", expires_after={"anchor": "last_active_at", "days": 1}
            )
        )
        library = Knowledge(client, StoreRef(row.id, p.owner, identity=p.identity))
        try:
            yield library
        finally:
            library._active = False
            deleted = await _finish_close(
                client._do(lambda: stores.delete(row.id), cleanup=True)
            )
            if not deleted.deleted or deleted.id != row.id:
                raise InferenceError("delete_unconfirmed")
