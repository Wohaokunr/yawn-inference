"""Explicit per-client routing, resource lifetime, retries and token counters."""

from __future__ import annotations

import asyncio
import math
import time
from collections import Counter
from typing import TYPE_CHECKING, Any, Protocol

from .clients import ClientPool
from .errors import InferenceError, classify_llm_error
from .retry import TRANSIENT_ERRORS
from .transport import message_result, request_completion, response_deltas
from .usage import usage_tokens

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping

    from typing_extensions import Self

    from .model import Completion, Delta, Request, Route


class Transport(Protocol):
    async def complete(
        self, route: Route, request: Request, timeout: float
    ) -> Completion: ...


def _params(route: Route, request: Request, *, stream: bool) -> dict[str, Any]:
    args: dict[str, Any] = {
        "model": route.model,
        "messages": list(request.messages),
        "stream": stream,
    }
    if request.tools:
        args["tools"] = list(request.tools)
    if request.max_tokens is not None:
        args["max_tokens"] = request.max_tokens
    if route.api == "responses":
        from .openai import response_args

        return response_args("completion", args)
    if stream:
        args["stream_options"] = {"include_usage": True}
    return args


class Client:
    def __init__(
        self,
        routes: Mapping[str, Route],
        *,
        transport: Transport | None = None,
        timeout: float = 45.0,
        retries: int = 0,
    ) -> None:
        if (
            not math.isfinite(timeout)
            or timeout <= 0
            or type(retries) is not int
            or retries < 0
        ):
            raise ValueError("Invalid timeout or retry limit")
        self._routes = dict(routes)
        self._transport = transport
        self._timeout = timeout
        self._retries = retries
        self._pool = ClientPool()
        self.usage: Counter[str] = Counter()
        self._closed = False

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def close(self) -> None:
        self._closed = True
        await self._pool.close()

    def _route(self, name: str, request: Request) -> Route:
        if self._closed:
            raise InferenceError("closed")
        route = self._routes.get(name)
        if route is None:
            raise InferenceError("no_route")
        if request.tools and not route.tools:
            raise InferenceError("unsupported_tools")
        if not request.modalities <= route.modalities:
            raise InferenceError("unsupported_modality")
        return route

    def _client(self, name: str, route: Route) -> Any:
        return self._pool.get(
            name, route.base_url, route.key, proxy=route.proxy, retry=False
        )

    async def _request(
        self, name: str, route: Route, request: Request, timeout: float
    ) -> Completion:
        if self._transport is not None:
            return await self._transport.complete(route, request, timeout)
        responses = route.api == "responses"
        response = await request_completion(
            self._client(name, route),
            _params(route, request, stream=False),
            responses=responses,
            timeout=timeout,
        )
        if responses:
            from .openai import response_completion

            if response.error or response.status not in {
                "completed",
                "incomplete",
                None,
            }:
                raise InferenceError("incomplete")
            response = response_completion(response)
        if not response.choices:
            raise InferenceError("empty")
        choice = response.choices[0]
        return message_result(
            choice.message, choice.finish_reason, usage_tokens(response)
        )

    async def complete(self, request: Request, *, route: str = "default") -> Completion:
        target = self._route(route, request)
        deadline = time.monotonic() + self._timeout
        for attempt in range(self._retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise InferenceError("timeout")
            try:
                reply = await asyncio.wait_for(
                    self._request(route, target, request, remaining),
                    remaining,
                )
            except Exception as exc:  # noqa: BLE001 - normalize vendor and custom transport errors
                await self._retry(exc, attempt, deadline)
            else:
                self.usage.update(reply.usage)
                return reply
        raise InferenceError("unavailable")

    async def _retry(
        self, exc: Exception, attempt: int, deadline: float, *, published: bool = False
    ) -> None:
        kind = exc.kind if isinstance(exc, InferenceError) else classify_llm_error(exc)
        if published or attempt >= self._retries or kind not in TRANSIENT_ERRORS:
            raise InferenceError(kind) from None
        await asyncio.sleep(
            min(0.2 * 2**attempt, max(0.0, deadline - time.monotonic()))
        )

    async def stream(
        self, request: Request, *, route: str = "default"
    ) -> AsyncGenerator[Delta, None]:
        target = self._route(route, request)
        if self._transport is not None:
            raise InferenceError("unsupported_stream")
        deadline = time.monotonic() + self._timeout
        published = False
        usage: dict[str, int] = {}
        for attempt in range(self._retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise InferenceError("timeout")
            try:
                stream = await request_completion(
                    self._client(route, target),
                    _params(target, request, stream=True),
                    responses=target.api == "responses",
                    timeout=remaining,
                )
                try:
                    reader = response_deltas(
                        stream,
                        responses=target.api == "responses",
                        idle_timeout=remaining,
                    )
                    while True:
                        try:
                            part = await asyncio.wait_for(
                                reader.__anext__(), max(0, deadline - time.monotonic())
                            )
                        except StopAsyncIteration:
                            return
                        # Each chunk reports a snapshot, not an incremental charge.
                        for key, value in part.usage.items():
                            self.usage[key] += value - usage.get(key, 0)
                            usage[key] = value
                        published = True
                        yield part
                finally:
                    await stream.close()
            except Exception as exc:  # noqa: BLE001 - normalize vendor and custom transport errors
                # Even a usage-only chunk is observable. Never replay a partial stream.
                await self._retry(exc, attempt, deadline, published=published)
