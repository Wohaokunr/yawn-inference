"""Model data, transport-neutral response fields and stream aggregation."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable
from contextlib import aclosing
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal

from .errors import InferenceError
from .usage import usage_tokens


@dataclass(frozen=True, slots=True)
class Route:
    model: str
    base_url: str = field(repr=False)
    key: str = field(repr=False)
    api: Literal["chat", "responses"] = "chat"
    proxy: str | None = field(default=None, repr=False)
    modalities: frozenset[str] = frozenset({"text"})
    tools: bool = True

    def __post_init__(self) -> None:
        if (
            not all(
                isinstance(s, str) and s.strip()
                for s in (self.model, self.base_url, self.key)
            )
            or (self.proxy is not None and not isinstance(self.proxy, str))
            or self.api not in {"chat", "responses"}
        ):
            raise ValueError("Invalid model route")
        object.__setattr__(self, "modalities", frozenset(self.modalities))


@dataclass(frozen=True, slots=True)
class Request:
    messages: tuple[dict[str, Any], ...] = field(repr=False)
    tools: tuple[dict[str, Any], ...] = field(default=(), repr=False)
    max_tokens: int | None = None
    modalities: frozenset[str] = frozenset({"text"})
    _: KW_ONLY
    token_budget: int | None = None
    input_reserve: int = 0
    tool_choice: str | dict[str, Any] | None = None
    temperature: float | None = None
    reasoning_effort: str | None = None
    response_format: dict[str, Any] | None = field(default=None, repr=False)
    thinking: Literal["enabled", "disabled"] | None = None
    extra_body: dict[str, Any] | None = field(default=None, repr=False)
    current: Callable[[], Awaitable[bool]] | None = field(
        default=None, repr=False, compare=False
    )

    on_attempt: Callable[[], None] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if isinstance(self.tool_choice, dict):
            function = self.tool_choice.get("function")
            name = function.get("name") if isinstance(function, dict) else None
            if not isinstance(name, str) or not name or not self.allows_call(name):
                raise InferenceError("invalid_tool_choice")
        if self.max_tokens is not None and (
            type(self.max_tokens) is not int or self.max_tokens <= 0
        ):
            raise InferenceError("bad_request")

        if type(self.input_reserve) is not int or self.input_reserve < 0:
            raise InferenceError("bad_request")
        if self.token_budget is not None:
            if (
                type(self.token_budget) is not int
                or self.token_budget <= self.input_reserve
            ):
                raise InferenceError("bad_request")
            available = self.token_budget - self.input_reserve
            if self.max_tokens is None or self.max_tokens > available:
                object.__setattr__(self, "max_tokens", available)

    @property
    def allows_calls(self) -> bool:
        return bool(self.tools) and self.tool_choice != "none"

    def allows_call(self, name: str) -> bool:
        """A provider may ignore a named choice, even after a tools-only retry."""
        if not self.allows_calls:
            return False
        if isinstance(self.tool_choice, dict):
            target = (self.tool_choice.get("function") or {}).get("name")
            if target != name:
                return False
        return any(
            (tool.get("function") or {}).get("name") == name for tool in self.tools
        )

    async def check_access(
        self, endpoint: Callable[[], Awaitable[bool]] | None = None
    ) -> None:
        """Recheck a revocable request immediately before each transport attempt."""
        for current in (endpoint, self.current):
            if current is not None and await current() is not True:
                raise InferenceError("revoked")


def assistant_payload(
    text: str,
    calls: Iterable[tuple[str, str, str]],
    *,
    continuation: object = None,
    include_reasoning: bool = False,
) -> dict[str, Any]:
    """Encode (id, name, arguments) once for replay or Chat SDK consumers."""
    data: dict[str, Any] = {"role": "assistant", "content": text or None}
    tools = [
        {
            "id": identity,
            "type": "function",
            "function": {"name": name, "arguments": args},
        }
        for identity, name, args in calls
    ]
    if tools:
        data["tool_calls"] = tools
    if continuation is None or (not tools and getattr(continuation, "calls", ())):
        return data
    from .openai import assistant_turn

    return assistant_turn(continuation, data, include_reasoning=include_reasoning)


@dataclass(frozen=True, slots=True)
class Invocation:
    id: str
    name: str
    arguments: str = field(repr=False)


@dataclass(frozen=True, slots=True, repr=False)
class ChatReplay:
    scope: str
    reasoning_content: str
    text: str = ""
    calls: tuple[Invocation, ...] = ()


@dataclass(frozen=True, slots=True)
class Completion:
    text: str = field(default="", repr=False)
    calls: tuple[Invocation, ...] = ()
    finish: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    continuation: object = field(default=None, repr=False, compare=False)

    @property
    def outcome(self) -> str:
        """Classify a completed exchange without treating partial text as a final answer."""
        if self.finish == "content_filter":
            return "refused"
        if self.finish not in {"stop", "tool_calls"}:
            return "length" if self.finish == "length" else "incomplete"
        return "success" if self.calls or self.text.strip() else "empty"

    def __post_init__(self) -> None:
        # Custom transports may return Responses counts or omit a derivable total.
        if self.usage and (
            "input_tokens" in self.usage
            or "output_tokens" in self.usage
            or "total_tokens" not in self.usage
        ):
            counts = usage_tokens({"usage": self.usage})
            object.__setattr__(self, "usage", {**self.usage, **counts})
        if self.finish not in {"stop", "tool_calls"}:
            object.__setattr__(self, "calls", ())
            object.__setattr__(self, "continuation", None)
            if self.finish == "content_filter":
                object.__setattr__(self, "text", "")
            return
        calls = self.calls
        if (
            (self.finish == "tool_calls" and not calls)
            or any(
                not isinstance(call.id, str)
                or not call.id
                or not isinstance(call.name, str)
                or not call.name
                or not isinstance(call.arguments, str)
                for call in calls
            )
            or len({call.id for call in calls}) != len(calls)
        ):
            raise InferenceError("invalid_tool_calls")


@dataclass(frozen=True, slots=True)
class Delta:
    text: str = field(default="", repr=False)
    index: int | None = None
    call_id: str = ""
    name: str = ""
    arguments: str = field(default="", repr=False)
    finish: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    continuation: object = field(default=None, repr=False, compare=False)


@dataclass(slots=True, repr=False)
class _CallParts:
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)

    def assemble(self) -> Invocation:
        return Invocation(self.id, self.name, "".join(self.arguments))


class StreamCollector:
    """Accumulate interleaved call arguments by index, before exposing any call."""

    def __init__(self) -> None:
        self._text: list[str] = []
        self._calls: dict[int, _CallParts] = {}
        self._usage: dict[str, int] = {}
        self._finish: str | None = None
        self._continuation: object = None

    def feed(self, delta: Delta) -> None:
        if self._finish is not None and (
            delta.text or delta.index is not None or delta.finish is not None
        ):
            raise InferenceError("stream_after_finish")
        if delta.text:
            self._text.append(delta.text)
        if delta.index is None and (delta.call_id or delta.name or delta.arguments):
            raise InferenceError("invalid_tool_calls")
        if delta.index is not None:
            if type(delta.index) is not int or delta.index < 0:
                raise InferenceError("invalid_tool_calls")
            call = self._calls.get(delta.index)
            if call is None:
                call = self._calls[delta.index] = _CallParts()
            if delta.call_id and call.id and delta.call_id != call.id:
                raise InferenceError("invalid_tool_calls")
            call.id = delta.call_id or call.id
            call.name += delta.name
            if delta.arguments:
                call.arguments.append(delta.arguments)
        if delta.continuation is not None:
            self._continuation = delta.continuation
        if "total_tokens" in delta.usage:
            # The terminal snapshot can supersede a partial retry tally.
            self._usage.pop("reported_tokens", None)
        self._usage.update(delta.usage)
        if delta.finish is not None:
            self._finish = delta.finish

    def result(self) -> Completion:
        if not self._finish:
            raise InferenceError("stream_interrupted")
        success = self._finish in {"stop", "tool_calls"}
        if success and self._calls and max(self._calls) != len(self._calls) - 1:
            raise InferenceError("invalid_tool_calls")
        text = "".join(self._text)
        calls = (
            tuple(self._calls[k].assemble() for k in range(len(self._calls)))
            if success
            else ()
        )
        state = self._continuation if success else None
        if isinstance(state, ChatReplay):
            state = ChatReplay(state.scope, state.reasoning_content, text, calls)
        return Completion(text, calls, self._finish, dict(self._usage), state)


async def collect_stream(
    stream: AsyncGenerator[Delta, None],
    *,
    on_text: Callable[[str], Awaitable[None]] | None = None,
) -> Completion:
    """Deliver previews, close the reader on cancellation and commit only a complete stream."""
    collector = StreamCollector()
    try:
        async with aclosing(stream):
            async for part in stream:
                collector.feed(part)
                if on_text is not None and part.text:
                    await on_text(part.text)
        return collector.result()
    except InferenceError as exc:
        if exc.usage or not collector._usage:
            raise
        raise InferenceError(exc.kind, usage=collector._usage) from None
