"""The provider protocol lives here. A caller can bring its own async transport."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from .capabilities import ModelCapabilities, model_capabilities
from .clients import _finish_close
from .errors import InferenceError
from .model import Completion, Delta, Invocation, Request
from .usage import usage_tokens

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator

    from .clients import ClientPool


def request_params(
    model: str,
    request: Request,
    *,
    responses: bool,
    stream: bool,
    task: str = "completion",
    capabilities: ModelCapabilities | None = None,
    scope: str = "",
) -> dict[str, Any]:
    """Encode the same request for a pooled client or an existing SDK connection."""
    native = capabilities is not None and capabilities.protocol == "deepseek"
    params: dict[str, Any] = {
        "model": model,
        "messages": list(request.messages) if native else request.messages,
        "stream": stream,
    }
    if request.tools:
        params["tools"] = request.tools if responses else list(request.tools)
        if request.tool_choice is not None:
            params["tool_choice"] = request.tool_choice
    elif request.tool_choice not in (None, "none", "auto"):
        raise InferenceError("tool_choice_requires_tools")
    for key in (
        "max_tokens",
        "temperature",
        "reasoning_effort",
        "response_format",
    ):
        value = getattr(request, key)
        if value is not None:
            params[key] = value
    from .openai import chat_messages, response_args

    if request.extra_body is not None or request.thinking is not None:
        # The SDK overlays extra_body after encoding the authorized output cap.
        extra = dict(request.extra_body or {})
        if request.max_tokens is not None and not {
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
        }.isdisjoint(extra):
            raise InferenceError("bad_request")
        if not {
            "model",
            "messages",
            "input",
            "tools",
            "tool_choice",
            "stream",
            "store",
        }.isdisjoint(extra):
            raise InferenceError("conflicting_extra_body")
        if request.thinking is not None:
            extra["thinking"] = {"type": request.thinking}
        if responses and not native and "thinking" in extra:
            del extra["thinking"]
            warnings.warn(
                "Responses omitted thinking. Use reasoning_effort on compatible models.",
                stacklevel=2,
            )
        if extra:
            params["extra_body"] = extra
    if native:
        from .deepseek import configure_generation

        assert capabilities is not None
        configure_generation(params, capabilities, responses=responses)
    if responses:
        return response_args(task, params, scope=scope, native=native)
    params["messages"] = chat_messages(
        params["messages"],
        scope=scope,
        replay=native and bool(request.tools),
    )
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
    base_url: str = ""
    provider: str = ""
    disable_retries: bool = field(default=False, kw_only=True)
    pool: ClientPool | None = field(default=None, kw_only=True)
    capabilities: ModelCapabilities = field(init=False)
    _scope: str = field(init=False)
    params: dict[str, Any] = field(default_factory=dict, init=False)
    response: Any = field(default=None, init=False)
    result: Completion | None = field(default=None, init=False)
    usage: dict[str, int] = field(default_factory=dict, init=False)
    first_text_seconds: float | None = field(default=None, init=False)
    _busy: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        url = str(getattr(self.client, "base_url", "") or self.base_url)
        self.capabilities = model_capabilities(url, self.model)
        # A continuation must not follow a model, protocol, tenant or key change.
        identity = (
            self.provider,
            url.rstrip("/"),
            self.model,
            self.responses,
            getattr(self.client, "api_key", None),
        )
        self._scope = hashlib.sha256(repr(identity).encode()).hexdigest()
        if self.pool is not None and self._scope in self.pool.unsupported_choices:
            self.without_choice = True

    @property
    def _native(self) -> bool:
        return self.capabilities.protocol == "deepseek"

    def observation(self) -> tuple[dict[str, Any], Any]:
        """Expose public turns and usage, never replay state or reasoning text."""
        params = dict(self.params)
        key = "input" if "input" in params else "messages"
        if key in params:
            params[key] = [
                {
                    k: v
                    for k, v in item.items()
                    if k not in {"reasoning", "reasoning_content"}
                }
                for item in params[key]
                if item.get("type") != "reasoning"
            ]
        raw = self.response
        if "questions" in params and raw is not None:
            return params, SimpleNamespace(
                model=self.model,
                usage=getattr(raw, "usage", None),
                answers=getattr(raw, "answers", None) or [],
            )
        result = self.result
        if result is None:
            return params, None
        message = SimpleNamespace(
            content=result.text,
            tool_calls=[
                SimpleNamespace(id=call.id, type="function", function=call)
                for call in result.calls
            ],
        )
        return params, SimpleNamespace(
            id=getattr(raw, "id", None),
            model=self.model,
            usage=getattr(raw, "usage", None),
            choices=[SimpleNamespace(message=message, finish_reason=result.finish)],
        )

    @contextmanager
    def _exchange(self) -> Iterator[None]:
        if self._busy:
            raise InferenceError("endpoint_busy")
        self.response = None
        self.result = None
        self.usage = {}
        self.params = {}
        self.first_text_seconds = None
        self._busy = True
        try:
            yield
        finally:
            self._busy = False

    def _start(self, request: Request) -> tuple[Any, float]:
        deadline = time.monotonic() + self.timeout
        client = self.client
        guarded = self.current is not None or request.current is not None
        if (
            guarded
            or self.disable_retries
            or request.on_attempt is not None
            or request.token_budget is not None
        ) and getattr(client, "max_retries", 0):
            # Hidden SDK retries cannot recheck access. Leave the shared client intact.
            client = client.with_options(max_retries=0)
        return client, deadline

    async def _authorize(self, request: Request, deadline: float) -> float:
        """Check access in the caller's task and charge it to the same deadline."""
        if self.current is not None or request.current is not None:
            from anyio import move_on_after

            with move_on_after(deadline - time.monotonic()) as scope:
                await request.check_access(self.current)
            if scope.cancel_called:
                raise asyncio.TimeoutError
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError
        return remaining

    async def decide(
        self,
        request: Request,
        questions: list[dict[str, Any]],
        *,
        route: str = "decision",
    ) -> dict[str, float | bool | str] | None:
        """Return a complete batch of named answers or None, retaining billed usage."""
        from .openai import decision_params, decision_values

        with self._exchange():
            client, deadline = self._start(request)
            self.params = decision_params(
                route, self.model, request.messages, questions
            )
            remaining = await self._authorize(request, deadline)
            if request.on_attempt:
                request.on_attempt()
            self.response = await asyncio.wait_for(
                client.decisions.create(**self.params), remaining
            )
            self.usage = usage_tokens(self.response)
            return decision_values(
                getattr(self.response, "answers", None) or [], questions
            )

    async def _send(self, request: Request, route: str, *, stream: bool) -> Any:
        from .openai import tool_choice_unsupported, without_tool_choice

        client, deadline = self._start(request)
        while True:
            choice = request.tool_choice if request.tools else None
            if choice is not None and self.without_choice:
                warnings.warn(
                    "Provider does not support tool_choice. Filtering the tool list cannot force a call.",
                    stacklevel=2,
                )
                request = replace(
                    request,
                    tools=tuple(without_tool_choice(list(request.tools), choice)),
                    tool_choice=None,
                )
                choice = None
            self.params = request_params(
                self.model,
                request,
                responses=self.responses,
                stream=stream,
                task=route,
                capabilities=self.capabilities,
                scope=self._scope,
            )
            remaining = await self._authorize(request, deadline)
            try:
                if request.on_attempt:
                    request.on_attempt()
                return await request_completion(
                    client,
                    self.params,
                    responses=self.responses,
                    timeout=remaining,
                )
            except InferenceError as exc:
                self.usage.update(exc.usage)
                raise
            except Exception as exc:
                if self._native:
                    from .deepseek import is_input_refusal

                    if is_input_refusal(getattr(exc, "status_code", None), str(exc)):
                        raise InferenceError("content_filter") from None
                    raise
                # A rejection with no bill cannot fund an unmetered second request.
                if (
                    request.token_budget is not None
                    or choice is None
                    or not tool_choice_unsupported(exc)
                ):
                    raise
                self.without_choice = True
                if self.pool is not None:
                    self.pool.unsupported_choices.add(self._scope)

    async def stream(
        self, request: Request, *, route: str = "completion"
    ) -> AsyncGenerator[Delta, None]:
        """The timeout bounds stream acquisition and each idle interval."""
        with self._exchange():
            started = time.monotonic()
            structured = self._native and _json_mode(request)
            fragments: list[str] = []
            names: dict[int, str] = {}
            rejected = False
            terminal = None
            stream = await self._send(request, route, stream=True)
            try:
                async for part in response_deltas(
                    stream,
                    responses=self.responses,
                    idle_timeout=self.timeout,
                    scope=self._scope,
                    replay=self._native and bool(request.tools),
                ):
                    self.usage.update(part.usage)
                    if part.index is not None:
                        if not request.allows_calls:
                            rejected = True
                        else:
                            names[part.index] = names.get(part.index, "") + part.name
                    if part.finish in {"stop", "tool_calls"} and names:
                        rejected = any(
                            not request.allows_call(n) for n in names.values()
                        )
                    # Chat may bill in a final usage-only chunk after finish_reason.
                    if rejected and not part.usage:
                        continue
                    if part.text:
                        if self.first_text_seconds is None and part.text.strip():
                            self.first_text_seconds = time.monotonic() - started
                        if structured:
                            fragments.append(part.text)
                            continue
                    if part.finish and self._native:
                        # Native validation may fail. Drain any trailing usage first.
                        terminal = part
                        continue
                    yield part
                if rejected:
                    raise InferenceError("invalid_tool_calls")
                if terminal and terminal.finish:
                    _check_finish(terminal.finish)
                    if structured and terminal.finish == "stop":
                        text = "".join(fragments)
                        _validate_object(text)
                        yield Delta(text=text)
                    yield terminal
            except InferenceError as exc:
                self.usage.update(exc.usage)
                raise InferenceError(exc.kind, usage=self.usage) from None
            finally:
                await _finish_close(stream.close())

    async def complete(
        self, request: Request, *, route: str = "completion"
    ) -> Completion:
        with self._exchange():
            raw = await self._send(request, route, stream=False)
            self.usage = usage_tokens(raw)
            try:
                self.result = self._decode(request, raw)
            except InferenceError as exc:
                raise InferenceError(exc.kind, usage=self.usage) from None
            self.response = raw
            return self.result

    def _decode(self, request: Request, raw: Any) -> Completion:
        from .openai import ChatReplay, response_completion

        replay = self._native and bool(request.tools)
        if self.responses:
            result = response_completion(
                raw, self.usage, scope=self._scope, replay_text=replay
            )
        else:
            if not raw.choices:
                raise InferenceError("empty")
            choice = raw.choices[0]
            result = message_result(choice.message, choice.finish_reason, self.usage)
            reasoning = getattr(choice.message, "reasoning_content", None)
            if (
                replay
                and isinstance(reasoning, str)
                and result.finish in {"stop", "tool_calls"}
            ):
                result = replace(
                    result,
                    continuation=ChatReplay(
                        self._scope, reasoning, result.text, result.calls
                    ),
                )
        if any(not request.allows_call(c.name) for c in result.calls):
            raise InferenceError("invalid_tool_calls")
        if self._native:
            _check_finish(result.finish)
            if result.finish == "stop" and not result.calls and _json_mode(request):
                _validate_object(result.text)
        return result


def _check_finish(finish: str) -> None:
    if finish in {"aborted", "insufficient_system_resource"}:
        raise InferenceError("server")
    if finish not in {"stop", "tool_calls", "length", "content_filter"}:
        raise InferenceError("incomplete")


def _json_mode(request: Request) -> bool:
    return (request.response_format or {}).get("type") == "json_object"


def _validate_object(text: str) -> None:
    if not text.strip():
        raise InferenceError("empty")
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        raise InferenceError("invalid_json") from None
    if not isinstance(value, dict):
        raise InferenceError("invalid_json")


def message_result(
    message: object, finish: str | None = None, usage: dict[str, int] | None = None
) -> Completion:
    """Normalize a provider message without retaining its payload in logs."""
    parts = getattr(message, "tool_calls", None) or ()
    reason = finish or ("tool_calls" if parts else "stop")
    if getattr(message, "refusal", None):
        reason = "content_filter"
    if reason not in {"stop", "tool_calls", "length"}:
        parts = ()
    calls = []
    try:
        for part in parts:
            if getattr(part, "type", "function") != "function":
                raise InferenceError("invalid_tool_calls")
            fn = part.function
            calls.append(Invocation(part.id, fn.name, fn.arguments))
    except AttributeError:
        raise InferenceError("invalid_tool_calls") from None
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
    stream: Any,
    *,
    responses: bool,
    idle_timeout: float,
    scope: str = "",
    replay: bool = False,
) -> AsyncGenerator[Delta, None]:
    from .openai import ChatReplay, response_completion

    source = stream.__aiter__()
    reasoning: list[str] = []
    finished = False
    previews: list[str] = []
    refused = False
    while True:
        try:
            chunk = await asyncio.wait_for(source.__anext__(), timeout=idle_timeout)
        except StopAsyncIteration:
            if not finished:
                raise InferenceError("stream_interrupted") from None
            return
        if not responses:
            # Chat can send a usage-only chunk after its last choice.
            if usage := usage_tokens(chunk):
                yield Delta(usage=usage)
            if not chunk.choices:
                continue
        if finished:
            raise InferenceError("stream_after_finish")
        if responses:
            if chunk.type == "response.output_text.delta":
                previews.append(chunk.delta)
                yield Delta(text=chunk.delta)
            elif chunk.type in {
                "response.completed",
                "response.incomplete",
                "response.failed",
                "error",
            }:
                final = getattr(chunk, "response", None)
                # A malformed or disabled tool call can abort dispatch before the
                # terminal delta. Account for the provider's final usage first.
                usage = usage_tokens(final)
                if usage:
                    yield Delta(usage=usage)
                if final is None or (
                    chunk.type != "response.completed"
                    and getattr(final, "status", None) not in {"failed", "incomplete"}
                ):
                    raise InferenceError("incomplete")
                value = response_completion(
                    final, usage, scope=scope, replay_text=replay
                )
                if value.text:
                    prefix = "".join(previews)
                    if not value.text.startswith(prefix):
                        raise InferenceError("stream_mismatch")
                    if suffix := value.text[len(prefix) :]:
                        yield Delta(text=suffix)
                for index, call in enumerate(value.calls):
                    yield Delta(
                        index=index,
                        call_id=call.id,
                        name=call.name,
                        arguments=call.arguments,
                    )
                # Let the SDK consume the HTTP/1.1 body before returning it to the pool.
                finished = True
                yield Delta(finish=value.finish, continuation=value.continuation)
            continue
        choice = chunk.choices[0]
        part = choice.delta
        if replay and isinstance(
            piece := getattr(part, "reasoning_content", None), str
        ):
            reasoning.append(piece)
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
            finished = True
            finish = "content_filter" if refused else finish
            state = (
                ChatReplay(scope, "".join(reasoning))
                if reasoning and finish in {"stop", "tool_calls"}
                else None
            )
            yield Delta(finish=finish, continuation=state)
