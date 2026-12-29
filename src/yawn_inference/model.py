"""Model data, transport-neutral response fields and stream aggregation."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal

from .errors import InferenceError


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
            not self.model
            or not self.base_url
            or not self.key
            or self.api not in {"chat", "responses"}
        ):
            raise ValueError("Invalid model route")


@dataclass(frozen=True, slots=True)
class Request:
    messages: tuple[dict[str, Any], ...] = field(repr=False)
    tools: tuple[dict[str, Any], ...] = field(default=(), repr=False)
    max_tokens: int | None = None
    modalities: frozenset[str] = frozenset({"text"})
    _: KW_ONLY
    tool_choice: str | dict[str, Any] | None = None
    temperature: float | None = None
    reasoning_effort: str | None = None
    response_format: dict[str, Any] | None = field(default=None, repr=False)
    thinking: Literal["enabled", "disabled"] | None = None
    extra_body: dict[str, Any] | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class Invocation:
    id: str
    name: str
    arguments: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class Completion:
    text: str = field(default="", repr=False)
    calls: tuple[Invocation, ...] = ()
    finish: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    continuation: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        calls = self.calls
        if (
            (self.finish == "tool_calls" and not calls)
            or any(not call.id or not call.name for call in calls)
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


class StreamCollector:
    """Accumulate interleaved call arguments by index, before exposing any call."""

    def __init__(self) -> None:
        self._text: list[str] = []
        self._calls: dict[int, Invocation] = {}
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
            previous = self._calls.get(delta.index, Invocation("", "", ""))
            if delta.call_id and previous.id and delta.call_id != previous.id:
                raise InferenceError("invalid_tool_calls")
            self._calls[delta.index] = Invocation(
                delta.call_id or previous.id,
                previous.name + delta.name,
                previous.arguments + delta.arguments,
            )
        if delta.continuation is not None:
            self._continuation = delta.continuation
        self._usage.update(delta.usage)
        if delta.finish is not None:
            self._finish = delta.finish

    def result(self) -> Completion:
        if not self._finish:
            raise InferenceError("stream_interrupted")
        calls = tuple(self._calls[k] for k in sorted(self._calls))
        if self._finish not in {"stop", "tool_calls"}:
            calls = ()
        return Completion(
            "".join(self._text),
            calls,
            self._finish,
            dict(self._usage),
            self._continuation,
        )
