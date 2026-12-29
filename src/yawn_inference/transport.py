"""The provider protocol lives here. A caller can bring its own async transport."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from .errors import InferenceError
from .model import Completion, Delta, Invocation, Request
from .usage import usage_tokens

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable


def request_params(
    model: str,
    request: Request,
    *,
    responses: bool,
    stream: bool,
    task: str = "completion",
) -> dict[str, Any]:
    """Encode the same request for a pooled client or an existing SDK connection."""
    params: dict[str, Any] = {
        "model": model,
        "messages": list(request.messages),
        "stream": stream,
    }
    if request.tools:
        params["tools"] = list(request.tools)
        if request.tool_choice is not None:
            params["tool_choice"] = request.tool_choice
    for key in (
        "max_tokens",
        "temperature",
        "reasoning_effort",
        "response_format",
        "extra_body",
    ):
        value = getattr(request, key)
        if value is not None:
            params[key] = value
    if responses:
        from .openai import response_args

        return response_args(task, params)
    if stream:
        params["stream_options"] = {"include_usage": True}
    return params


@dataclass(slots=True, repr=False)
class Endpoint:
    """One exchange on a borrowed SDK client, with per-request diagnostics."""

    client: Any
    model: str
    timeout: float
    responses: bool = False
    current: Callable[[], Awaitable[bool]] | None = None
    without_choice: bool = False
    params: dict[str, Any] = field(default_factory=dict, init=False)
    response: Any = field(default=None, init=False)
    usage: dict[str, int] = field(default_factory=dict, init=False)

    async def stream(
        self, request: Request, *, route: str = "completion"
    ) -> AsyncGenerator[Delta, None]:
        """The timeout bounds stream acquisition and each idle interval."""
        self.response = None
        self.usage = {}
        self.params = request_params(
            self.model, request, responses=self.responses, stream=True, task=route
        )
        if self.current is not None and await self.current() is not True:
            raise InferenceError("revoked")
        stream = await request_completion(
            self.client, self.params, responses=self.responses, timeout=self.timeout
        )
        try:
            async for part in response_deltas(
                stream, responses=self.responses, idle_timeout=self.timeout
            ):
                self.usage.update(part.usage)
                yield part
        finally:
            await stream.close()

    async def complete(
        self, request: Request, *, route: str = "completion"
    ) -> Completion:
        from .openai import (
            response_completion,
            tool_choice_unsupported,
            without_tool_choice,
        )

        deadline = time.monotonic() + self.timeout
        self.response = None
        self.usage = {}
        self.params = {}
        while True:
            choice = request.tool_choice if request.tools else None
            if choice is not None and self.without_choice:
                request = replace(
                    request,
                    tools=tuple(without_tool_choice(list(request.tools), choice)),
                    tool_choice=None,
                )
                choice = None
            if self.current is not None and await self.current() is not True:
                raise InferenceError("revoked")
            self.params = request_params(
                self.model, request, responses=self.responses, stream=False, task=route
            )
            try:
                raw = await request_completion(
                    self.client,
                    self.params,
                    responses=self.responses,
                    timeout=deadline - time.monotonic(),
                )
            except Exception as exc:
                if choice is None or not tool_choice_unsupported(exc):
                    raise
                self.without_choice = True
                continue
            break

        self.usage = usage_tokens(raw)
        if self.responses:
            if raw.error or raw.status not in {"completed", "incomplete", None}:
                raise InferenceError(
                    "server" if raw.status == "failed" else "incomplete"
                )
            raw = response_completion(raw)
        self.response = raw
        if not raw.choices:
            raise InferenceError("empty")
        choice = raw.choices[0]
        if choice.finish_reason == "length" and getattr(
            choice.message, "tool_calls", None
        ):
            raise InferenceError("invalid_tool_calls")
        return message_result(choice.message, choice.finish_reason, self.usage)


def message_result(
    message: object, finish: str | None = None, usage: dict[str, int] | None = None
) -> Completion:
    """Normalize a provider message without retaining its payload in logs."""
    parts = getattr(message, "tool_calls", None) or ()
    reason = finish or ("tool_calls" if parts else "stop")
    if getattr(message, "refusal", None):
        reason = "content_filter"
    if reason not in {"stop", "tool_calls"}:
        parts = ()
    calls = []
    for part in parts:
        fn = getattr(part, "function", None)
        if fn is None or getattr(part, "type", "function") != "function":
            raise InferenceError("invalid_tool_calls")
        identity = getattr(part, "id", None)
        name = getattr(fn, "name", None)
        args = getattr(fn, "arguments", None)
        if (
            not isinstance(identity, str)
            or not isinstance(name, str)
            or not isinstance(args, str)
        ):
            raise InferenceError("invalid_tool_calls")
        calls.append(Invocation(identity, name, args))
    return Completion(
        getattr(message, "content", None) or "",
        tuple(calls),
        reason,
        usage or {},
        message,
    )


async def request_completion(
    client: Any, params: dict[str, Any], *, responses: bool, timeout: float
) -> Any:
    """Return one raw response, preserving error status and delivery semantics."""
    endpoint = client.responses if responses else client.chat.completions
    return await asyncio.wait_for(endpoint.create(**params), timeout=timeout)


async def response_deltas(
    stream: Any, *, responses: bool, idle_timeout: float
) -> AsyncIterator[Delta]:
    source = stream.__aiter__()
    has_text = False
    refused = False
    while True:
        try:
            chunk = await asyncio.wait_for(source.__anext__(), timeout=idle_timeout)
        except StopAsyncIteration:
            if responses:
                raise InferenceError("stream_interrupted") from None
            return
        if responses:
            if chunk.type in {"response.failed", "response.incomplete", "error"}:
                if usage := usage_tokens(getattr(chunk, "response", None)):
                    yield Delta(usage=usage)
                raise InferenceError("incomplete")
            if chunk.type == "response.output_text.delta":
                has_text |= bool(chunk.delta)
                yield Delta(text=chunk.delta)
            elif chunk.type == "response.completed":
                from .openai import response_completion

                final = chunk.response
                items = getattr(final, "output", None)
                if items:
                    choice = response_completion(final).choices[0]
                    value = message_result(
                        choice.message, choice.finish_reason, usage_tokens(final)
                    )
                    if not has_text and value.text and value.finish == "stop":
                        yield Delta(text=value.text)
                    for index, call in enumerate(value.calls):
                        yield Delta(
                            index=index,
                            call_id=call.id,
                            name=call.name,
                            arguments=call.arguments,
                        )
                    yield Delta(
                        finish=value.finish,
                        usage=value.usage,
                        continuation=value.continuation,
                    )
                else:
                    yield Delta(finish="stop", usage=usage_tokens(final))
                return
            continue
        if usage := usage_tokens(chunk):
            yield Delta(usage=usage)
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        part = choice.delta
        refused |= bool(getattr(part, "refusal", None))
        if not refused and (text := getattr(part, "content", None)):
            yield Delta(text=text)
        for call in getattr(part, "tool_calls", None) or ():
            if getattr(call, "type", None) not in {None, "function"}:
                raise InferenceError("unsupported_tool")
            fn = call.function
            yield Delta(
                index=call.index,
                call_id=call.id or "",
                name=fn.name or "" if fn else "",
                arguments=fn.arguments or "" if fn else "",
            )
        if finish := getattr(choice, "finish_reason", None):
            yield Delta(finish="content_filter" if refused else finish)
