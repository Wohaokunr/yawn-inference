"""The provider protocol lives here. A caller can bring its own async transport."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from .errors import InferenceError
from .model import Completion, Delta, Invocation
from .usage import usage_tokens

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def message_result(
    message: object, finish: str | None = None, usage: dict[str, int] | None = None
) -> Completion:
    """Normalize a provider message without retaining its payload in logs."""
    calls = []
    for part in getattr(message, "tool_calls", None) or ():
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
    reason = finish or ("tool_calls" if calls else "stop")
    if getattr(message, "refusal", None):
        reason = "content_filter"
    if reason not in {"stop", "tool_calls"}:
        calls.clear()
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
