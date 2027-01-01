"""Explicit per-client routing, resource lifetime, retries and token counters."""

from __future__ import annotations

import asyncio
import math
import time
from collections import Counter
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

from .clients import ClientPool
from .errors import InferenceError, classify_llm_error
from .model import Delta, Request, Route
from .retry import TRANSIENT_ERRORS, retry_after_seconds
from .transport import Endpoint
from .usage import combine_usage

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Mapping

    from typing_extensions import Self

    from .model import Completion


async def complete(route: Route, request: str | Request) -> Completion:
    """Make one request, closing the owned connection before returning."""
    if isinstance(request, str):
        request = Request(({"role": "user", "content": request},))
    if not isinstance(route, Route) or not isinstance(request, Request):
        raise TypeError("Expected a Route and either text or a Request")
    async with Client({"default": route}) as client:
        return await client.complete(request)


class Transport(Protocol):
    async def complete(
        self, route: Route, request: Request, timeout: float
    ) -> Completion: ...


@dataclass(slots=True)
class _Dispatch:
    """One authorized transport boundary, independent of the outcome category."""

    notify: Callable[[], None] | None
    sent: bool = False

    def __call__(self) -> None:
        if self.notify is not None:
            self.notify()
        self.sent = True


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

    def _check_open(self) -> None:
        if self._closed:
            raise InferenceError("closed")

    def _route(self, name: str, request: Request) -> Route:
        self._check_open()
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

    def _endpoint(self, name: str, route: Route, timeout: float) -> Endpoint:
        self._check_open()
        return Endpoint(
            self._client(name, route),
            route.model,
            timeout,
            responses=route.api == "responses",
            base_url=route.base_url,
            provider=name,
            pool=self._pool,
        )

    async def _request(
        self,
        name: str,
        route: Route,
        request: Request,
        timeout: float,
    ) -> Completion:
        if self._transport is not None:
            await request.check_access()
            self._check_open()
            try:
                if request.on_attempt:
                    request.on_attempt()
                reply = await self._transport.complete(route, request, timeout)
            except InferenceError as exc:
                self.usage.update(exc.usage)
                raise
            self.usage.update(reply.usage)
            if any(not request.allows_call(c.name) for c in reply.calls):
                raise InferenceError("invalid_tool_calls", usage=reply.usage)
            return reply
        endpoint = self._endpoint(name, route, timeout)
        try:
            return await endpoint.complete(request)
        finally:
            self.usage.update(endpoint.usage)

    async def complete(self, request: Request, *, route: str = "default") -> Completion:
        from anyio import fail_after

        target = self._route(route, request)
        deadline = time.monotonic() + self._timeout
        prior: dict[str, int] | None = None
        for attempt in range(self._retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise InferenceError("timeout", usage=prior)
            dispatch = _Dispatch(request.on_attempt)
            try:
                # Access checks can belong to the calling task's transaction.
                with fail_after(remaining):
                    reply = await self._request(
                        route, target, replace(request, on_attempt=dispatch), remaining
                    )
                if prior is None:
                    return reply
                return replace(reply, usage=combine_usage(prior, reply.usage))
            except Exception as exc:  # noqa: BLE001 - normalize vendor and custom transport errors
                counts = exc.usage if isinstance(exc, InferenceError) else {}
                request, prior = await self._retry(
                    request,
                    exc,
                    attempt,
                    deadline,
                    prior,
                    counts if dispatch.sent else None,
                )
        raise InferenceError("unavailable")

    async def _retry(
        self,
        request: Request,
        exc: Exception,
        attempt: int,
        deadline: float,
        prior: dict[str, int] | None,
        charge: dict[str, int] | None,
        *,
        published: bool = False,
    ) -> tuple[Request, dict[str, int]]:
        kind = classify_llm_error(exc)
        # A failed check is not another unmetered request. Only a dispatched
        # attempt may invalidate an exact total or trigger a transport retry.
        if charge is None:
            raise InferenceError(kind, usage=prior) from None
        usage = combine_usage(prior, charge)
        if published or attempt >= self._retries or kind not in TRANSIENT_ERRORS:
            raise InferenceError(kind, usage=usage) from None
        if request.token_budget is not None:
            spent = charge.get("total_tokens")
            if type(spent) is not int or spent < 0:
                raise InferenceError("usage_missing", usage=usage) from None
            if spent + request.input_reserve >= request.token_budget:
                raise InferenceError("budget", usage=usage) from None
            request = replace(request, token_budget=request.token_budget - spent)
        delay = max(0.2 * 2**attempt, retry_after_seconds(exc) or 0)
        if delay >= deadline - time.monotonic():
            raise InferenceError(kind, usage=usage) from None
        await asyncio.sleep(delay)
        return request, usage

    async def stream(
        self, request: Request, *, route: str = "default"
    ) -> AsyncGenerator[Delta, None]:
        from anyio import fail_after

        target = self._route(route, request)
        if self._transport is not None:
            raise InferenceError("unsupported_stream")
        deadline = time.monotonic() + self._timeout
        published = False
        prior: dict[str, int] | None = None
        usage: dict[str, int] = {}

        def record(snapshot: dict[str, int]) -> None:
            # A chunk or terminal error can repeat this attempt's latest charge.
            for key, value in snapshot.items():
                self.usage[key] += value - usage.get(key, 0)
                usage[key] = value

        for attempt in range(self._retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise InferenceError("timeout", usage=prior)
            usage.clear()
            dispatch = _Dispatch(request.on_attempt)
            try:
                endpoint = self._endpoint(route, target, remaining)
                outbound = replace(request, on_attempt=dispatch)
                async with aclosing(endpoint.stream(outbound)) as reader:
                    while True:
                        try:
                            with fail_after(deadline - time.monotonic()):
                                part = await anext(reader)
                        except StopAsyncIteration:
                            # A successful retry may never emit a usage event.
                            if (
                                prior
                                and not usage
                                and (partial := combine_usage(prior, {}))
                            ):
                                yield Delta(usage=partial)
                            return
                        if part.usage:
                            record(part.usage)
                            if prior is not None:
                                part = replace(part, usage=combine_usage(prior, usage))
                        published = True
                        yield part
            except Exception as exc:  # noqa: BLE001 - normalize vendor and custom transport errors
                if dispatch.sent and isinstance(exc, InferenceError):
                    record(exc.usage)
                # Even a usage-only chunk is observable. Never replay a partial stream.
                request, prior = await self._retry(
                    request,
                    exc,
                    attempt,
                    deadline,
                    prior,
                    usage if dispatch.sent else None,
                    published=published,
                )
