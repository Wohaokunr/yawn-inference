"""Explicit per-client routing, resource lifetime, retries and token counters."""

from __future__ import annotations

import asyncio
import math
import sys
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from .clients import ClientPool, _finish_close
from .content import Turn
from .errors import InferenceError, classify_llm_error
from .model import Completion, Delta, Prompt, Request, StreamCollector, _Attempt, _State
from .provider import Provider, Route
from .retry import TRANSIENT_ERRORS, retry_after_seconds
from .usage import check_usage, combine_usage, record_usage

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterator,
        Awaitable,
        Callable,
        Mapping,
        Sequence,
    )

    import httpx
    from typing_extensions import Self

    from .decisions import Decision, Evidence, Question
    from .transport import Endpoint

# Cancel once so the protocol can still await I/O in its finally block.
if sys.version_info >= (3, 11):
    from asyncio import timeout as _timeout
else:
    from async_timeout import timeout as _timeout


_Result = TypeVar("_Result", "Completion", "Decision")


def _as_request(value: str | Request) -> Request:
    if isinstance(value, str):
        return Request((Turn("user", value),))
    if not isinstance(value, Request):
        raise TypeError("Expected text or a Request")
    return value


async def complete(route: Route, request: str | Request) -> Completion:
    """Make one request, closing the owned connection before returning."""
    async with Client(route) as client:
        return await client.complete(request)


async def decide(
    route: Route, evidence: Evidence, *, questions: Sequence[Question]
) -> Decision:
    """Ask independent questions in one Decisions request."""
    async with Client(route) as client:
        return await client.decide(evidence, questions=questions)


class Transport(Protocol):
    async def complete(
        self, route: Route, request: Request, timeout: float
    ) -> Completion: ...


T = TypeVar("T")


class Client:
    def __init__(
        self,
        routes: Route | Provider | Mapping[str, Route],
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
        if isinstance(routes, Provider):
            self._routes: dict[str, Route] = {}
            self._provider: Provider | None = routes
        else:
            self._routes = (
                {"default": routes} if isinstance(routes, Route) else dict(routes)
            )
            # Only an unambiguous default can also select the service.
            default = self._routes.get("default") if len(self._routes) == 1 else None
            self._provider = default.provider if default else None
        if (
            transport is not None
            and len(self._routes) > 1
            and "default" not in self._routes
        ):
            raise ValueError("The legacy transport needs an explicit default route")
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
        if self._closed:
            return
        self._closed = True
        await self._pool.close()

    @property
    def provider(self) -> Provider:
        if self._provider is None:
            raise InferenceError("expected_provider_client")
        return self._provider

    def _sdk(self):
        self._check_open()
        return self._pool._sdk(self.provider)

    def _http(self) -> httpx.AsyncClient:
        self._check_open()
        return self._pool._http("default", self.provider)

    def _native(self):
        self._check_open()
        return self._pool._native(self.provider)

    async def _authorize_service(self) -> None:
        check = self.provider.current
        if check:
            from anyio import move_on_after

            with move_on_after(self._timeout) as guard:
                if await check() is not True:
                    raise InferenceError("revoked")
            if guard.cancel_called:
                raise InferenceError("timeout")
        self._check_open()

    async def _deliver(self, usage: dict[str, int]) -> None:
        """Settle direct reads even if permission changes before delivery."""
        self.usage.update(usage)
        if self.provider.current:
            try:
                await self._authorize_service()
            except Exception as exc:  # noqa: BLE001 - include only classified errors
                raise InferenceError(classify_llm_error(exc), usage=usage) from None

    async def _do(
        self,
        send: Callable[[], Awaitable[T]],
        *,
        read: bool = False,
        cleanup: bool = False,
    ) -> T:
        """One bounded operation. Do not replay mutations or streaming bodies."""
        from anyio import fail_after

        until = time.monotonic() + self._timeout
        for attempt in range(self._retries + 1):
            try:
                with fail_after(until - time.monotonic()):
                    if not cleanup:
                        await self._authorize_service()
                    self.usage["attempts"] += 1
                    return await send()
            except (asyncio.TimeoutError, TimeoutError):
                raise InferenceError("timeout") from None
            except Exception as exc:
                if isinstance(exc, InferenceError) and exc.usage:
                    check_usage(exc.usage)
                    self.usage.update(exc.usage)
                    raise
                kind = {404: "not_found", 410: "expired"}.get(
                    getattr(exc, "status_code", 0)
                ) or classify_llm_error(exc)
                delay = max(0.2 * 2**attempt, retry_after_seconds(exc) or 0)
                if (
                    not read
                    or kind not in TRANSIENT_ERRORS
                    or attempt >= self._retries
                    or time.monotonic() + delay >= until
                ):
                    raise InferenceError(kind) from None
                await asyncio.sleep(delay)
        raise InferenceError("unavailable")

    def _check_open(self) -> None:
        if self._closed:
            raise InferenceError("closed")

    def _resolve(self, route: str | Route) -> tuple[str, Route]:
        if isinstance(route, Route):
            if not self._provider or route.provider != self._provider:
                raise InferenceError("wrong_endpoint")
            return "default", route
        target = self._routes.get(route)
        if target is None:
            raise InferenceError("no_route")
        return route, target

    def _route(self, name: str | Route, request: Request) -> tuple[str, Route]:
        self._check_open()
        key, route = self._resolve(name)
        if (
            route.provider
            and route.provider.owner
            and request.owner
            and route.provider.owner != request.owner
        ):
            raise InferenceError("wrong_owner")
        if (request.tools or request.hosted) and not route.tools:
            raise InferenceError("unsupported_tools")
        if not request.modalities <= route.modalities:
            raise InferenceError("unsupported_modality")
        for kind in request.modalities:
            if kind == "text":
                continue
            supported = getattr(route.capabilities, kind + "_input", None)
            if supported is False or (
                route.provider and route.provider._external and supported is not True
            ):
                raise InferenceError("unsupported_modality")
        return key, route

    def _client(self, name: str, route: Route) -> Any:
        return self._pool.get(
            name, route.base_url, route.key, proxy=route.proxy, retry=False
        )

    def _endpoint(self, name: str, route: Route, attempt: _Attempt) -> Endpoint:
        self._check_open()
        from .transport import Endpoint

        return Endpoint(
            self._client(name, route),
            route.model,
            attempt.remaining(),
            provider=name,
            pool=self._pool,
            _binding=route,
            _attempt=attempt,
        )

    def route_identity(self, route: str | Route = "default") -> str:
        return self._resolve(route)[1].recovery_key

    async def check_access(
        self, request: Request, *, route: str | Route = "default"
    ) -> None:
        """Revalidate a live grant without a model request, e.g. before resuming a write."""
        from anyio import fail_after

        _, target = self._route(route, request)
        with fail_after(self._timeout):
            await request.check_access(
                target.provider.current if target.provider else None
            )
        self._check_open()

    def _prompt(self, name: str, route: Route, request: Request) -> Prompt:
        provider = route.provider
        assert provider is not None
        http = self._pool._http(name, provider) if provider.base_url else None
        return request._prompt(route, http)

    def _legacy(self, name: str, route: Route) -> Transport | None:
        # Explicit operations always belong to their provider. A client-wide
        # override may only serve the one default (or sole) legacy binding.
        if (route.provider and route.provider._external) or (
            len(self._routes) > 1 and name != "default"
        ):
            return None
        return self._transport

    async def _request(self, name: str, route: Route, attempt: _Attempt) -> Completion:
        request = route._generation(attempt.request)
        provider = route.provider
        if provider and provider.complete is not None:
            prompt = self._prompt(name, route, request)
            await attempt.check(send=True)
            reply = await provider.complete(prompt)
            if not isinstance(reply, Completion):
                raise InferenceError("invalid_response")
            if reply.continuation is not None:
                reply = replace(
                    reply,
                    continuation=_State(
                        request._scope(route, reply.calls), reply.continuation
                    ),
                )
        elif transport := self._legacy(name, route):
            from .transport import legacy_request

            request = legacy_request(route, request)
            timeout = await attempt.check(send=True)
            reply = await transport.complete(route, request, timeout)
        else:
            return await self._endpoint(name, route, attempt).complete(request)
        request._check_calls(reply)
        return reply

    async def complete(
        self, request: str | Request, *, route: str | Route = "default"
    ) -> Completion:
        return await self._execute(_as_request(request), route, self._request)

    async def decide(
        self,
        evidence: Evidence,
        *,
        questions: Sequence[Question],
        route: str | Route = "default",
    ) -> Decision:
        request = evidence if isinstance(evidence, Request) else Request(())
        items = tuple(questions)
        if any(q.images for q in items):
            request = replace(request, modalities=request.modalities | {"image"})

        async def send(name: str, target: Route, attempt: _Attempt) -> Decision:
            outbound = attempt.request
            provider = target.provider
            if provider and callable(provider.decisions):
                from .decisions import check_batch, checked_decision

                check_batch(
                    outbound, items, target.capabilities, provider, target.base_url
                )
                http = self._pool._http(name, provider)
                await attempt.check(send=True)
                result = await provider.decisions(http, target.model, evidence, items)
                return checked_decision(items, result)
            if self._legacy(name, target) or target.capabilities.decisions is False:
                raise InferenceError("unsupported_decisions")
            return await self._endpoint(name, target, attempt)._decide(
                outbound, items, route=name, evidence=evidence
            )

        return await self._execute(request, route, send)

    async def _execute(
        self,
        request: Request,
        route: str | Route,
        send: Callable[[str, Route, _Attempt], Awaitable[_Result]],
    ) -> _Result:
        from .decisions import Decision

        name, target = self._route(route, request)
        current = target.provider.current if target.provider else None
        deadline = time.monotonic() + self._timeout
        prior: dict[str, int] | None = None
        for attempt in range(self._retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise InferenceError("timeout", usage=prior)
            dispatch = _Attempt(request, deadline, current, self._check_open)
            reply = None
            try:
                # Access checks can belong to the calling task's transaction.
                async with _timeout(remaining):
                    reply = await send(name, target, dispatch)
                    self.usage.update(reply.usage)
                    await dispatch.check()
                if prior is None:
                    return reply
                if isinstance(reply, Decision):
                    reply = replace(reply, attempts=attempt + 1)
                return replace(reply, usage=combine_usage(prior, reply.usage))
            except Exception as exc:  # noqa: BLE001 - normalize vendor and custom transport errors
                # A completed exchange must not be retried if the delivery check fails.
                if reply is not None:
                    raise InferenceError(
                        classify_llm_error(exc), usage=combine_usage(prior, reply.usage)
                    ) from None
                counts = exc.usage if isinstance(exc, InferenceError) else {}
                if dispatch.sent and counts:
                    counts = record_usage({}, counts, account=self.usage)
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
        # A lost response can follow an already executed server-side action.
        if (
            published
            or attempt >= self._retries
            or kind not in TRANSIENT_ERRORS
            or not request.retryable
            or request._has_hosted
        ):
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
        self, request: str | Request, *, route: str | Route = "default"
    ) -> AsyncGenerator[Delta, None]:
        request = _as_request(request)
        name, target = self._route(route, request)
        request = target._generation(request, stream=True)
        if self._legacy(name, target):
            raise InferenceError("unsupported_stream")
        provider = target.provider
        operation = provider.stream if provider else None
        current = provider.current if provider else None
        deadline = time.monotonic() + self._timeout
        prior: dict[str, int] | None = None
        usage: dict[str, int] = {}

        for attempt in range(self._retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise InferenceError("timeout", usage=prior)
            usage.clear()
            dispatch = _Attempt(request, deadline, current, self._check_open)
            published = False
            endpoint = None
            terminal = None
            calls = StreamCollector()
            try:
                if operation is not None:
                    async with _timeout(remaining):
                        prompt = self._prompt(name, target, request)
                        await dispatch.check(send=True)
                        reader = operation(prompt)
                else:
                    endpoint = self._endpoint(name, target, dispatch)
                    reader = endpoint.stream(request)
                try:
                    while True:
                        async with _timeout(dispatch.remaining()):
                            try:
                                part = await anext(reader)
                            except StopAsyncIteration:
                                break
                            if not isinstance(part, Delta):
                                raise InferenceError("invalid_response")
                            if part.usage:
                                record_usage(
                                    usage,
                                    part.usage,
                                    incremental=part.incremental,
                                    account=self.usage,
                                )
                                if prior is not None or part.incremental:
                                    part = replace(
                                        part,
                                        usage=combine_usage(prior, usage),
                                        incremental=False,
                                    )
                            await dispatch.check()
                        calls._observe(part)
                        if part.finish is not None:
                            # Commit calls and state only after a clean EOF and close.
                            terminal = part
                            continue
                        published = True
                        yield part
                finally:
                    try:
                        if endpoint is None:
                            await _finish_close(reader.aclose())
                        else:
                            # The SDK reader already shields its underlying close.
                            await reader.aclose()
                    finally:
                        if endpoint is not None and dispatch.sent and endpoint.usage:
                            record_usage(usage, endpoint.usage, account=self.usage)
                if terminal is None:
                    raise InferenceError("stream_interrupted")
                verified = calls._verify(request)
                if terminal.finish not in {"stop", "tool_calls"}:
                    terminal = Delta(
                        finish=terminal.finish,
                        usage=terminal.usage,
                        text=""
                        if terminal.finish == "content_filter"
                        else terminal.text,
                    )
                elif operation is not None and terminal.continuation is not None:
                    state = _State(
                        request._scope(target, verified), terminal.continuation
                    )
                    terminal = replace(terminal, continuation=state)
                if prior is not None or terminal.usage:
                    terminal = replace(terminal, usage=combine_usage(prior, usage))
                await dispatch.check()
                yield terminal
                return
            except Exception as exc:  # noqa: BLE001 - classify untrusted transport errors
                if dispatch.sent and isinstance(exc, InferenceError) and exc.usage:
                    record_usage(usage, exc.usage, account=self.usage)
                request, prior = await self._retry(
                    request,
                    exc,
                    attempt,
                    deadline,
                    prior,
                    usage if dispatch.sent else None,
                    published=published or terminal is not None,
                )


@asynccontextmanager
async def service(
    target: Provider | Client, *, timeout: float = 45.0
) -> AsyncIterator[Client]:
    """The same implementation borrows a persistent client or owns a short one."""
    if isinstance(target, Provider):
        async with Client(target, timeout=timeout) as client:
            yield client
    else:
        target._check_open()
        yield target
