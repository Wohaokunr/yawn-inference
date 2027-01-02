"""Model data, transport-neutral response fields and stream aggregation."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from . import chat
from .chat import ChatReplay, assistant_payload  # noqa: F401 - prior import paths
from .content import (
    Artifact,
    Discovery,
    HostedCall,
    Invocation,
    Media,
    Part,
    Text,
    Tool,
    Turn,
)
from .errors import InferenceError
from .hosted import HostedTool
from .provider import Route
from .usage import record_usage

if TYPE_CHECKING:
    import httpx

    from .capabilities import ModelCapabilities


def _tool_name(tool: Tool | dict[str, Any]) -> str:
    return tool.name if isinstance(tool, Tool) else chat.tool_name(tool)


@dataclass(frozen=True, slots=True, repr=False)
class _State:
    scope: str
    value: object


@dataclass(frozen=True, slots=True, repr=False)
class Prompt:
    """Only the authorized inputs of one dispatch, without policy callbacks or credentials."""

    model: str
    turns: tuple[Turn, ...]
    tools: tuple[Tool, ...]
    tool_choice: str | Tool | None
    max_tokens: int | None
    temperature: float | None
    output_schema: dict[str, Any] | None
    strict_output: bool
    http: httpx.AsyncClient | None


@dataclass(frozen=True, slots=True)
class Request:
    messages: tuple[Turn | dict[str, Any], ...] = field(repr=False)
    tools: tuple[Tool | dict[str, Any], ...] = field(default=(), repr=False)
    max_tokens: int | None = None
    modalities: frozenset[str] = frozenset({"text"})
    _: KW_ONLY
    hosted: tuple[HostedTool, ...] = ()
    tool_search: Literal["client", "server"] | None = None
    owner: str = field(default="", repr=False)
    retryable: bool = True
    token_budget: int | None = None
    input_reserve: int = 0
    tool_choice: str | Tool | dict[str, Any] | None = None
    temperature: float | None = None
    reasoning_effort: str | None = None
    response_format: dict[str, Any] | None = field(default=None, repr=False)
    output_schema: dict[str, Any] | None = field(default=None, repr=False)
    strict_output: bool = False
    thinking: Literal["enabled", "disabled"] | None = None
    extra_body: dict[str, Any] | None = field(default=None, repr=False)
    current: Callable[[], Awaitable[bool]] | None = field(
        default=None, repr=False, compare=False
    )

    on_attempt: Callable[[], None] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        for msg in self.messages:
            if isinstance(msg, dict):
                kinds = chat.media_kinds(msg)
            elif isinstance(msg.content, str):
                continue
            else:
                kinds = {p.kind for p in msg.content if isinstance(p, Media)}
            if kinds and not kinds <= self.modalities:
                object.__setattr__(self, "modalities", self.modalities | kinds)
        if isinstance(self.tool_choice, (Tool, dict)):
            name = _tool_name(self.tool_choice)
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
    def _has_hosted(self) -> bool:
        return bool(self.hosted) or any(
            isinstance(t, dict) and chat.is_hosted(t) for t in self.tools
        )

    @property
    def allows_calls(self) -> bool:
        return bool(self.tools) and self.tool_choice != "none"

    def allows_call(self, name: str) -> bool:
        if not self.allows_calls:
            return False
        choice = self.tool_choice
        if isinstance(choice, (Tool, dict)) and _tool_name(choice) != name:
            return False
        return any(_tool_name(t) == name for t in self.tools)

    def _check_calls(self, result: Completion) -> None:
        if result.calls and any(
            not self.allows_call(c.name)
            or (
                not c.arguments
                and not any(
                    isinstance(t, dict) and chat.accepts_empty(t, c.name)
                    for t in self.tools
                )
            )
            for c in result.calls
        ):
            raise InferenceError("invalid_tool_calls", usage=result.usage)

    def _validate(self, caps: ModelCapabilities) -> None:
        if self.reasoning_effort == "none" and caps.reasoning_none is False:
            raise InferenceError("unsupported_reasoning")
        if self.output_schema is not None and self.response_format is not None:
            raise InferenceError("conflicting_format")
        if self.strict_output:
            if self.output_schema is None:
                raise InferenceError("missing_schema")
            if not caps.json_schema:
                raise InferenceError("unsupported_format")
        if (
            self.tools
            and (
                caps.functions == "disabled"
                or caps.functions == "non_reasoning"
                and self.reasoning_effort != "none"
            )
            and any(isinstance(t, Tool) or not chat.is_hosted(t) for t in self.tools)
        ):
            raise InferenceError("unsupported_function_mode")
        if not (self.tools or self.hosted) and self.tool_choice not in (
            None,
            "none",
            "auto",
        ):
            raise InferenceError("tool_choice_requires_tools")

    def _functions(self) -> tuple[Tool, ...]:
        return tuple(chat.function(t) if isinstance(t, dict) else t for t in self.tools)

    def _scope(self, route: Route, calls: tuple[Invocation, ...]) -> str:
        from hashlib import sha256

        # Private continuations are narrower than a recoverable public transcript.
        scope = (
            route.recovery_key,
            route.proxy,
            self.owner,
            self.current is not None,
            tuple((call.id, call.name, call.arguments) for call in calls),
            tuple((t.name, t.description, t.parameters) for t in self._functions()),
            _tool_name(self.tool_choice)
            if isinstance(self.tool_choice, (Tool, dict))
            else self.tool_choice,
        )
        return sha256(repr(scope).encode()).hexdigest()

    def _prompt(self, route: Route, http: httpx.AsyncClient | None) -> Prompt:
        self._validate(route.capabilities)
        if (
            self.hosted
            or self.tool_search is not None
            or self.thinking is not None
            or self.reasoning_effort is not None
            or self.extra_body is not None
            or self.response_format is not None
        ):
            raise InferenceError("unsupported_native_options")
        tools = self._functions()
        if tools and (
            any(not t.name for t in tools) or len({t.name for t in tools}) != len(tools)
        ):
            raise InferenceError("invalid_tool")
        choice = self.tool_choice
        if isinstance(choice, (Tool, dict)):
            name = (
                choice.name if isinstance(choice, Tool) else chat.function(choice).name
            )
            choice = next(t for t in tools if t.name == name)
        elif choice not in (None, "auto", "none", "required"):
            raise InferenceError("invalid_tool_choice")
        turns = []
        for item in self.messages:
            turn = chat.read_turn(item) if isinstance(item, dict) else item
            if turn.continuation is not None:
                state = turn.continuation
                calls = tuple(p for p in turn.parts if isinstance(p, Invocation))
                if not isinstance(state, _State) or state.scope != self._scope(
                    route, calls
                ):
                    raise InferenceError("wrong_continuation")
                turn = replace(turn, continuation=state.value)
            if not isinstance(turn.content, str):
                for part in turn.content:
                    if isinstance(part, Media) and not isinstance(
                        part.source, (str, bytes)
                    ):
                        raise InferenceError("unbound_file")
            turns.append(turn)
        return Prompt(
            route.model,
            tuple(turns),
            tools,
            choice,
            self.max_tokens,
            self.temperature,
            self.output_schema,
            self.strict_output,
            http,
        )

    async def check_access(
        self, endpoint: Callable[[], Awaitable[bool]] | None = None
    ) -> None:
        """Recheck a revocable request immediately before each transport attempt."""
        for tool in self.hosted:
            if tool.owner and tool.owner != self.owner:
                raise InferenceError("wrong_owner")
            if tool.current and await tool.current() is not True:
                raise InferenceError("revoked")
        for current in (endpoint, self.current):
            if current is not None and await current() is not True:
                raise InferenceError("revoked")


@dataclass(slots=True)
class _Attempt:
    """One deadline and one dispatch counter for all model operations."""

    request: Request
    deadline: float
    current: Callable[[], Awaitable[bool]] | None
    check_open: Callable[[], None] | None = None
    sent: bool = False

    def remaining(self) -> float:
        delay = self.deadline - time.monotonic()
        if delay <= 0:
            raise asyncio.TimeoutError
        return delay

    async def check(self, *, send: bool = False) -> float:
        request = self.request
        if self.current or request.current or request.hosted:
            from anyio import move_on_after

            with move_on_after(self.remaining()) as scope:
                await request.check_access(self.current)
            if scope.cancel_called:
                raise asyncio.TimeoutError
        if self.check_open:
            self.check_open()
        return self.start() if send else self.remaining()

    def start(self) -> float:
        remaining = self.remaining()
        if self.request.on_attempt:
            self.request.on_attempt()
        self.sent = True
        return remaining


@dataclass(frozen=True, slots=True)
class Completion:
    text: str = field(default="", repr=False)
    calls: tuple[Invocation, ...] = ()
    finish: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    continuation: object = field(default=None, repr=False, compare=False)

    parts: tuple[Part, ...] = field(default=(), repr=False, kw_only=True)

    @property
    def lookup(self) -> Discovery | None:
        return next(
            (
                p
                for p in self.parts
                if isinstance(p, Discovery)
                and p.execution == "client"
                and p.loaded is None
            ),
            None,
        )

    def supply_tools(self, names: tuple[str, ...]) -> Completion:
        """Answer the pending tool search. Definitions are rebuilt from the next authorized request."""
        from .discovery import supply_tools

        return supply_tools(self, names)

    def turn(self) -> Turn:
        """Carry only the public transcript and the opaque, scoped continuation."""
        if self.finish not in {"stop", "tool_calls"}:
            raise InferenceError("incomplete")
        content = (
            tuple(p for p in self.parts if isinstance(p, (Text, Invocation)))
            if self.calls
            else self.text
        )
        return Turn("assistant", content, continuation=self.continuation)

    @property
    def searched(self) -> bool:
        calls = [
            p for p in self.parts if isinstance(p, HostedCall) and p.action == "search"
        ]
        counted = bool(self.usage.get("searches") or self.usage.get("image_searches"))
        if not calls:
            return counted
        return any(p.status == "completed" and (counted or p.sources) for p in calls)

    @property
    def outcome(self) -> str:
        """Classify a completed exchange without treating partial text as a final answer."""
        if self.finish == "content_filter":
            return "refused"
        if self.finish not in {"stop", "tool_calls"}:
            return "length" if self.finish == "length" else "incomplete"
        return (
            "success"
            if self.calls
            or self.lookup
            or self.text.strip()
            or any(
                isinstance(p, Artifact) and p.origin != "preview" for p in self.parts
            )
            else "empty"
        )

    def __post_init__(self) -> None:
        if self.usage or not isinstance(self.usage, dict):
            object.__setattr__(self, "usage", record_usage({}, self.usage))
        if self.finish not in {"stop", "tool_calls"}:
            object.__setattr__(self, "calls", ())
            object.__setattr__(self, "continuation", None)
            object.__setattr__(self, "parts", ())
            if self.finish == "content_filter":
                object.__setattr__(self, "text", "")
            return
        calls = self.calls
        if not self.parts and (self.text or self.calls):
            object.__setattr__(
                self,
                "parts",
                (Text(self.text), *self.calls) if self.text else self.calls,
            )
        elif self.parts:
            ordered = tuple(p for p in self.parts if isinstance(p, Invocation))
            if ordered and ordered != calls:
                raise InferenceError("invalid_tool_calls", usage=self.usage)
            if calls and not ordered:
                object.__setattr__(self, "parts", self.parts + calls)
        if not calls and self.finish == "stop":
            return
        if (
            (self.finish == "tool_calls" and not calls)
            or any(
                not isinstance(call, Invocation)
                or not isinstance(call.id, str)
                or not call.id
                or not isinstance(call.name, str)
                or not call.name
                or not isinstance(call.arguments, str)
                for call in calls
            )
            or len({call.id for call in calls}) != len(calls)
        ):
            raise InferenceError("invalid_tool_calls", usage=self.usage)
        if calls:
            import json

            for call in calls:
                try:
                    # Empty arguments are a legacy no-parameter Chat call.
                    if call.arguments and not isinstance(
                        json.loads(call.arguments), dict
                    ):
                        raise ValueError
                except (ValueError, RecursionError):
                    raise InferenceError(
                        "invalid_tool_calls", usage=self.usage
                    ) from None


@dataclass(frozen=True, slots=True)
class Delta:
    preview: Artifact | None = field(default=None, repr=False, kw_only=True)
    incremental: bool = field(default=False, kw_only=True)
    parts: tuple[Part, ...] = field(default=(), repr=False, kw_only=True)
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
        self._parts: tuple[Part, ...] = ()

    def feed(self, delta: Delta) -> None:
        self._observe(delta)
        if delta.text:
            self._text.append(delta.text)
        if delta.usage:
            record_usage(self._usage, delta.usage, incremental=delta.incremental)

    def _observe(self, delta: Delta) -> None:
        """Validate the call sequence without retaining the consumer's text or bill."""
        if self._finish is not None and (
            delta.text
            or delta.index is not None
            or delta.finish is not None
            or delta.parts
            or delta.preview is not None
            or delta.continuation is not None
        ):
            raise InferenceError("stream_after_finish")
        if delta.index is None and (delta.call_id or delta.name or delta.arguments):
            raise InferenceError("invalid_tool_calls")
        if delta.index is not None:
            if (
                type(delta.index) is not int
                or delta.index < 0
                or not all(
                    isinstance(v, str)
                    for v in (delta.call_id, delta.name, delta.arguments)
                )
            ):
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
        if delta.parts:
            if not delta.finish:
                raise InferenceError("uncommitted_parts")
            self._parts = delta.parts
        if delta.continuation is not None:
            if not delta.finish:
                raise InferenceError("uncommitted_state")
            self._continuation = delta.continuation
        if delta.finish is not None:
            self._finish = delta.finish

    def _verify(self, request: Request) -> tuple[Invocation, ...]:
        if not self._finish:
            raise InferenceError("stream_interrupted")
        if self._calls or self._parts or self._finish == "tool_calls":
            result = self.result()
            request._check_calls(result)
            return result.calls
        return ()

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
        return Completion(
            text, calls, self._finish, dict(self._usage), state, parts=self._parts
        )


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
