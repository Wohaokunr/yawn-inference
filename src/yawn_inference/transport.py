"""Native SDK exchanges and the legacy dictionary transport boundary."""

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

from . import chat
from .capabilities import (
    ModelCapabilities,
    endpoint_name,
    model_capabilities,
    service_identity,
)
from .clients import _finish_close
from .content import HostedCall, Part, Text
from .errors import InferenceError
from .hosted import check_tools
from .model import (
    Completion,
    Delta,
    Invocation,
    Request,
    StreamCollector,
    _Attempt,
    _tool_name,
)
from .outputs import chat_parts
from .provider import Route
from .usage import usage_tokens

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator

    from .clients import ClientPool
    from .decisions import Decision, Evidence, Question


def legacy_request(route: Route, request: Request) -> Request:
    """Preserve the native Transport contract without encoding ordinary calls."""
    request = chat.chat_request(request)
    caps = route.capabilities
    if (
        request.tools
        or request.hosted
        or request.modalities - {"text"}
        or request.tool_search is not None
        or request.output_schema is not None
        or request.response_format is not None
        or request.thinking is not None
        or request.extra_body is not None
    ):
        _native_options(
            request,
            caps,
            route.api == "responses",
            False,
            route.identity,
            endpoint_name(route.base_url) in ("openai", "deepseek"),
        )
    else:
        request._validate(caps)
    return request


def _native_options(
    request: Request,
    capabilities: ModelCapabilities | None,
    responses: bool,
    stream: bool,
    _identity: str,
    _official: bool,
) -> dict[str, Any]:
    """Validate native options once, without serializing either SDK API."""
    native = capabilities is not None and capabilities.protocol == "deepseek"
    params: dict[str, Any] = {"stream": stream}
    request._validate(capabilities or ModelCapabilities())
    if (
        capabilities
        and not native
        and capabilities.max_output_tokens
        and request.max_tokens
        and request.max_tokens > capabilities.max_output_tokens
    ):
        raise InferenceError("output_limit")
    if request.hosted and any(
        t._identity and t._identity != _identity for t in request.hosted
    ):
        raise InferenceError("wrong_endpoint")
    if request.modalities - {"text"}:
        from .media import media_messages

        params["messages"] = media_messages(
            request,
            capabilities or ModelCapabilities(),
            responses,
            _identity,
            _official,
        )
    else:
        params["messages"] = [chat.message(m) for m in request.messages]
    if request.tools or request.hosted:
        params["tools"] = [chat.declaration(t) for t in request.tools]
        if request.hosted:
            params["tools"].extend(tool.encode() for tool in request.hosted)
        if request.tool_choice is not None:
            params["tool_choice"] = chat.choice(request.tool_choice)
    for key in (
        "max_tokens",
        "temperature",
        "reasoning_effort",
        "response_format",
    ):
        value = getattr(request, key)
        if value is not None:
            params[key] = value
    if request.output_schema is not None:
        fmt = (capabilities or ModelCapabilities()).output_format(
            request.output_schema, strict=request.strict_output
        )
        if fmt is not None:
            params["response_format"] = fmt
    if request.extra_body is not None or request.thinking is not None:
        # The SDK overlays extra_body after encoding the authorized output cap.
        extra = dict(request.extra_body or {})
        if not {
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
            "text",
            "response_format",
            "include",
            "background",
            "background_options",
            "parallel_tool_calls",
            "prompt_cache_key",
            "prompt_cache_retention",
            "conversation",
            "previous_response_id",
            "prompt",
            "instructions",
            "max_tool_calls",
            "web_search_options",
            "functions",
            "function_call",
            "service_tier",
            "completion_window",
            "modalities",
            "n",
            "stream_options",
            "audio",
        }.isdisjoint(extra):
            raise InferenceError("conflicting_extra_body")
        if (
            not {"reasoning", "reasoning_effort"}.isdisjoint(extra)
            and (
                request.reasoning_effort is not None
                or capabilities
                and (
                    capabilities.protocol == "openai"
                    or capabilities.reasoning_none is False
                )
            )
        ) or (request.thinking is not None and "thinking" in extra):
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
    if request.tool_search is not None:
        if (
            not responses
            or capabilities is None
            or capabilities.tool_search not in ("both", "client")
            or request.tool_search not in ("server", "client")
            or (request.tool_search == "server" and capabilities.tool_search != "both")
            or not request.tools
            or request.tool_choice not in (None, "auto")
        ):
            raise InferenceError("unsupported_tool_search")
        params["_search"] = request.tool_search
    if params.get("tools"):
        check_tools(
            params, capabilities, responses=responses, grants=len(request.hosted)
        )
    if native:
        from .deepseek import configure_generation

        assert capabilities is not None
        configure_generation(params, capabilities, responses=responses)
    return params


def request_params(
    model: str,
    request: Request,
    *,
    responses: bool,
    stream: bool,
    task: str = "completion",
    capabilities: ModelCapabilities | None = None,
    scope: str = "",
    _identity: str = "",
    _official: bool = False,
) -> dict[str, Any]:
    """Encode the same request for a pooled client or an existing SDK connection."""
    from .openai import chat_messages, response_args

    params = _native_options(
        request, capabilities, responses, stream, _identity, _official
    )
    params["model"] = model
    native = capabilities is not None and capabilities.protocol == "deepseek"
    if responses:
        return response_args(task, params, scope=scope, native=native)
    if capabilities and capabilities.protocol == "openai" and "max_tokens" in params:
        params["max_completion_tokens"] = params.pop("max_tokens")
    params["messages"] = chat_messages(
        params["messages"],
        scope=scope,
        replay=native and bool(request.tools or request.hosted),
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
    _binding: Route | None = field(default=None, repr=False, kw_only=True)
    _attempt: _Attempt | None = field(default=None, repr=False, kw_only=True)
    capabilities: ModelCapabilities = field(init=False)
    _scope: str = field(init=False)
    _identity: str = field(init=False)
    _official: bool = field(init=False)
    params: dict[str, Any] = field(default_factory=dict, init=False)
    response: Any = field(default=None, init=False)
    result: Completion | None = field(default=None, init=False)
    usage: dict[str, int] = field(default_factory=dict, init=False)
    first_text_seconds: float | None = field(default=None, init=False)
    _busy: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self._binding:
            self.responses = self._binding.api == "responses"
            self.base_url = self._binding.base_url
            self.current = (
                self._binding.provider.current if self._binding.provider else None
            )
        url = str(getattr(self.client, "base_url", "") or self.base_url)
        self.base_url = url
        if self._binding and (url.rstrip("/"), self.model) != (
            self._binding.base_url.rstrip("/"),
            self._binding.model,
        ):
            raise InferenceError("wrong_endpoint")
        self.capabilities = (
            self._binding.capabilities
            if self._binding
            else model_capabilities(url, self.model, responses=self.responses)
        )
        self._identity = (
            self._binding.identity
            if self._binding
            else service_identity(url, str(getattr(self.client, "api_key", "")))
        )
        self._official = endpoint_name(url) in ("openai", "deepseek")
        # A continuation must not follow a model, protocol, tenant or key change.
        identity = (
            (self.provider, self._binding.recovery_key, self._binding.proxy)
            if self._binding
            else (
                self.provider,
                self._identity,
                self.model,
                self.responses,
                self.capabilities.protocol,
                self.current is not None,
            )
        )
        self._scope = hashlib.sha256(repr(identity).encode()).hexdigest()
        if self.pool is not None and self._scope in self.pool.unsupported_choices:
            self.without_choice = True

    @property
    def recovery_key(self) -> str:
        return self._binding.recovery_key if self._binding else self._scope

    def _context(self, request: Request) -> str:
        if not (
            request.owner
            or request.hosted
            or request.tool_search
            or request.current
            or request.tools
        ):
            return self._scope
        return hashlib.sha256(
            repr(
                (
                    self._scope,
                    request.owner,
                    request.current is not None,
                    tuple(_tool_name(t) for t in request.tools),
                    request.tool_search,
                    tuple(t.recovery_key for t in request.hosted),
                )
            ).encode()
        ).hexdigest()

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
                    if k
                    not in {
                        "reasoning",
                        "reasoning_content",
                        "server_tool_calls",
                        "signature",
                    }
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

    def _start(self, request: Request) -> tuple[Any, _Attempt]:
        if self._attempt is not None:
            return self.client, self._attempt
        deadline = time.monotonic() + self.timeout
        client = self.client
        if getattr(client, "max_retries", 0) and (
            self.disable_retries
            or self.current is not None
            or request.current is not None
            or request.on_attempt is not None
            or request.token_budget is not None
            or not request.retryable
            or request._has_hosted
        ):
            # Hidden SDK retries cannot recheck access. Leave the shared client intact.
            client = client.with_options(max_retries=0)
        return client, _Attempt(request, deadline, self.current)

    async def decide(
        self,
        request: Request,
        questions: list[dict[str, Any]],
        *,
        route: str = "decision",
    ) -> dict[str, float | bool | str] | None:
        """Return a complete batch of named answers or None, retaining billed usage."""
        try:
            batch = await self._decide(request, questions, route=route)
        except InferenceError as exc:
            if exc.kind == "invalid_decision":
                return None
            raise
        return batch.values()

    async def _decide(
        self,
        request: Request,
        questions: tuple[Question, ...] | list[dict[str, Any]],
        *,
        route: str,
        evidence: Evidence | None = None,
    ) -> Decision:
        from .decisions import check_batch, parse_decision

        with self._exchange():
            client, attempt = self._start(request)
            await attempt.check()
            provider = self._binding.provider if self._binding else None
            limited = check_batch(
                request, questions, self.capabilities, provider, self.base_url
            )
            source = evidence if evidence is not None else request
            if provider and provider.decisions == "openrouter":
                from . import openrouter as adapter

                if isinstance(questions, list):
                    raise InferenceError("unsupported_decision_options")
                self.params = adapter.decision_params(self.model, source, questions)
            else:
                from . import openai as adapter

                self.params, questions = adapter.decision_params(
                    route,
                    self.model,
                    source,
                    questions,
                    limited=limited,
                )
            remaining = attempt.start()
            self.response, answers = await asyncio.wait_for(
                adapter.send_decision(client, self.params), remaining
            )
            self.usage = usage_tokens(self.response)
            return parse_decision(
                answers, questions, self.usage, adapter.decision_answer
            )

    async def _send(self, request: Request, route: str, *, stream: bool) -> Any:
        from .openai import tool_choice_unsupported, without_tool_choice

        client, attempt = self._start(request)
        while True:
            choice = request.tool_choice if request.tools or request.hosted else None
            if choice is not None and self.without_choice:
                if request._has_hosted:
                    raise InferenceError("unsupported_tool_choice")
                warnings.warn(
                    "Provider does not support tool_choice. Filtering the tool list cannot force a call.",
                    stacklevel=2,
                )
                request = replace(
                    request,
                    tools=tuple(
                        without_tool_choice(
                            [chat.declaration(t) for t in request.tools],
                            chat.choice(choice),
                        )
                    ),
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
                scope=self._context(request),
                _identity=self._identity,
                _official=self._official,
            )
            remaining = await attempt.check(send=True)
            try:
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
                    or not request.retryable
                    or request._has_hosted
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
            guard = StreamCollector() if self._binding is None else None
            terminal = None
            scoped = any(t._files for t in request.hosted)
            withheld: list[Delta] = []
            stream = await self._send(request, route, stream=True)
            try:
                async for part in response_deltas(
                    stream,
                    responses=self.responses,
                    idle_timeout=self.timeout,
                    scope=self._context(request),
                    replay=self._native and bool(request.tools or request.hosted),
                ):
                    self.usage.update(part.usage)
                    if part.preview and not any(
                        t.get("type") == "image_generation" and t.get("partial_images")
                        for t in self.params.get("tools", ())
                    ):
                        raise InferenceError("unrequested_preview")
                    if part.parts:
                        self._check_hosted(part.parts, request)
                    if guard is not None:
                        guard._observe(part)
                    if part.text:
                        if self.first_text_seconds is None and part.text.strip():
                            self.first_text_seconds = time.monotonic() - started
                        if structured:
                            fragments.append(part.text)
                            continue
                    if part.finish and (self._native or guard is not None):
                        # Native validation may fail. Drain any trailing usage first.
                        terminal = part
                        continue
                    if scoped:
                        withheld.append(part)
                    else:
                        yield part
                if guard is not None:
                    guard._verify(request)
                if scoped:
                    await _Attempt(
                        request, started + self.timeout, self.current
                    ).check()
                    for item in withheld:
                        yield item
                if terminal and terminal.finish:
                    if self._native:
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
                result = self._decode(request, raw)
                if not self._binding and any(t._files for t in request.hosted):
                    await _Attempt(
                        request, time.monotonic() + self.timeout, self.current
                    ).check()
                self.result = result
            except InferenceError as exc:
                raise InferenceError(exc.kind, usage=self.usage) from None
            self.response = raw
            return self.result

    def _check_hosted(self, parts: tuple[Part, ...], request: Request) -> None:
        if not parts or (
            len(parts) == 1 and isinstance(parts[0], Text) and not parts[0].citations
        ):
            return
        from .discovery import verify_search

        verify_search(request.tool_search, self.params, parts)
        allowed = next((t._files for t in request.hosted if t._files), None)
        for part in parts:
            if allowed:
                if (
                    isinstance(part, HostedCall)
                    and part.name == "file_search"
                    and any(src.file_id not in allowed for src in part.sources)
                ):
                    raise InferenceError("invalid_search_scope")
                if isinstance(part, Text) and any(
                    c.source.file_id
                    and not c.source.container_id
                    and c.source.file_id not in allowed
                    for c in part.citations
                ):
                    raise InferenceError("invalid_search_scope")
            if isinstance(part, HostedCall) and (
                self.params.get("tool_choice") == "none"
                or not any(
                    t.get("type") == part.name for t in self.params.get("tools", ())
                )
            ):
                raise InferenceError("unrequested_tool")

    def _decode(self, request: Request, raw: Any) -> Completion:
        from .openai import response_completion

        replay = self._native and bool(request.tools or request.hosted)
        if self.responses:
            result = response_completion(
                raw, self.usage, scope=self._context(request), replay_text=replay
            )
        else:
            if getattr(raw, "error", None):
                raise InferenceError("server")
            if not raw.choices:
                raise InferenceError("empty")
            choice = raw.choices[0]
            result = message_result(choice.message, choice.finish_reason, self.usage)
            reasoning = getattr(choice.message, "reasoning_content", None)
            if (
                replay
                and (
                    isinstance(reasoning, str)
                    or getattr(choice.message, "server_tool_calls", None)
                )
                and result.finish in {"stop", "tool_calls"}
            ):
                result = replace(
                    result,
                    continuation=chat.ChatReplay(
                        self._context(request),
                        reasoning or "",
                        result.text,
                        result.calls,
                        tuple(getattr(choice.message, "server_tool_calls", None) or ()),
                    ),
                )
        self._check_hosted(result.parts, request)
        request._check_calls(result)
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
        parts=chat_parts(getattr(message, "content", None) or "", message),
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
    from .openai import response_completion

    source = stream.__aiter__()
    reasoning: list[str] = []
    replay_calls = StreamCollector() if replay else None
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
            if chunk.type == "response.image_generation_call.partial_image":
                from .images import _image

                yield Delta(
                    preview=_image(
                        chunk.partial_image_b64,
                        preview=True,
                        format=getattr(chunk, "output_format", None) or "",
                        size=getattr(chunk, "size", None) or "",
                        call_id=chunk.item_id,
                    )
                )
            elif chunk.type == "response.output_text.delta":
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
                try:
                    if final is None or (
                        chunk.type != "response.completed"
                        and getattr(final, "status", None)
                        not in {"failed", "incomplete"}
                    ):
                        raise InferenceError("incomplete")
                    value = response_completion(
                        final, usage, scope=scope, replay_text=replay
                    )
                except InferenceError as exc:
                    if usage:
                        yield Delta(usage=usage)
                    raise InferenceError(exc.kind, usage=usage) from None
                if value.usage:
                    yield Delta(usage=value.usage)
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
                yield Delta(
                    finish=value.finish,
                    continuation=value.continuation,
                    parts=value.parts,
                )
            continue
        choice = chunk.choices[0]
        part = choice.delta
        if (
            replay
            and (getattr(choice, "server_tool_event", None) or {}).get("type")
            == "step_reasoning_done"
        ):
            reasoning.clear()
        if replay and isinstance(
            piece := getattr(part, "reasoning_content", None), str
        ):
            reasoning.append(piece)
        refused |= bool(getattr(part, "refusal", None))
        if not refused and (text := getattr(part, "content", None)):
            if replay:
                previews.append(text)
            yield Delta(text=text)
        for call in getattr(part, "tool_calls", None) or ():
            if getattr(call, "type", None) not in {None, "function"}:
                raise InferenceError("unsupported_tool")
            fn = call.function
            fragment = Delta(
                index=call.index,
                call_id=call.id or "",
                name=fn.name or "" if fn else "",
                arguments=fn.arguments or "" if fn else "",
            )
            if replay_calls is not None:
                replay_calls.feed(fragment)
            yield fragment
        if finish := getattr(choice, "finish_reason", None):
            finished = True
            finish = "content_filter" if refused else finish
            server_calls = tuple(getattr(part, "server_tool_calls", None) or ())
            state = None
            if (
                replay_calls is not None
                and (reasoning or server_calls)
                and finish in {"stop", "tool_calls"}
            ):
                replay_calls.feed(Delta(finish=finish))
                state = chat.ChatReplay(
                    scope,
                    "".join(reasoning),
                    "".join(previews),
                    replay_calls.result().calls,
                    server_calls,
                )
            parts = chat_parts("".join(previews), part) if replay else ()
            yield Delta(finish=finish, continuation=state, parts=parts)
