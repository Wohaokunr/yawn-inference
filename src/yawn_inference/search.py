"""Direct Search and Fetch. No model or automatic file access."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .client import Client, Provider, service
from .content import Artifact, Source, Text, safe_url
from .errors import InferenceError
from .usage import check_usage, usage_tokens

if TYPE_CHECKING:
    import httpx


@dataclass(frozen=True, slots=True)
class Region:
    x_min: float = 0
    y_min: float = 0
    x_max: float = 1
    y_max: float = 1

    def __post_init__(self) -> None:
        if not (
            0 <= self.x_min < self.x_max <= 1 and 0 <= self.y_min < self.y_max <= 1
        ):
            raise ValueError("Invalid relative image region")


@dataclass(frozen=True, slots=True)
class Hit:
    source: Source
    content: tuple[Text | Artifact, ...]
    image: Artifact | None = None
    summary: str = field(default="", repr=False)
    score: float | None = None
    authority: int | None = None
    date: str | None = None
    site: str | None = None


@dataclass(frozen=True, slots=True)
class SearchResult:
    hits: tuple[Hit, ...]
    usage: dict[str, int]


@dataclass(frozen=True, slots=True)
class Page:
    source: Source
    text: str = field(repr=False)
    usage: dict[str, int]


def _link(url: Any) -> str:
    return url if safe_url(url) and len(url) <= 8192 else ""


async def _perplexity(http: httpx.AsyncClient, query: str, limit: int) -> SearchResult:
    from .clients import post_json

    raw = await post_json(
        http, "/search", {"query": query, "max_results": limit}, 32 * 1024**2
    )
    rows = raw.get("results")
    usage = usage_tokens(raw)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise InferenceError("invalid_search_result", usage=usage)
    hits = tuple(
        Hit(
            Source(row.get("url"), row.get("title"), row.get("snippet")),
            (),
            date=row.get("date"),
        )
        for row in rows
    )
    return SearchResult(hits, usage)


async def search(
    provider: Provider | Client,
    query: str | None = None,
    *,
    image: bytes | str | None = None,
    images: bool = False,
    region: Region | None = None,
    limit: int = 10,
    content: bool = False,
    question: str | None = None,
) -> SearchResult:
    """Pass bytes explicitly to upload an image, or an HTTP(S) URL for remote lookup."""
    async with service(provider) as client:
        protocol = client.provider.search
        if protocol is None:
            raise InferenceError("unsupported_search")
        if type(limit) is not int or limit < 1:
            raise InferenceError("bad_request")
        if protocol == "deepseek":
            from .deepseek import direct_search, search_body

            body = search_body(query, image, images, region, limit, content, question)
            result = await client._do(lambda: direct_search(client, body), read=True)
        else:
            if (
                images
                or image is not None
                or content
                or region is not None
                or question is not None
            ):
                raise InferenceError("unsupported_search_options")
            if not isinstance(query, str) or not query.strip():
                raise InferenceError("invalid_query")
            if protocol == "perplexity" and (limit > 20 or len(query.encode()) > 8192):
                raise InferenceError("bad_request")
            engine = _perplexity if protocol == "perplexity" else protocol
            result = await client._do(
                lambda: engine(client._http(), query, limit), read=True
            )
        if not isinstance(result, SearchResult):
            raise InferenceError("invalid_search_result")
        check_usage(result.usage)
        await client._deliver(result.usage)
        if (
            not isinstance(result.hits, tuple)
            or len(result.hits) > limit
            or any(
                not isinstance(hit, Hit)
                or not isinstance(hit.source, Source)
                or not _link(hit.source.url)
                or not isinstance(hit.source.title, str)
                or not isinstance(hit.source.snippet, str)
                for hit in result.hits
            )
        ):
            raise InferenceError("invalid_search_result", usage=result.usage)
        return result


async def fetch(provider: Provider | Client, url: str) -> Page:
    if not _link(url):
        raise InferenceError("invalid_url")
    async with service(provider) as client:
        if not client.provider.fetch:
            raise InferenceError("unsupported_fetch")
        from .deepseek import direct_fetch

        page = await client._do(lambda: direct_fetch(client, url), read=True)
        await client._deliver(page.usage)
        return page
