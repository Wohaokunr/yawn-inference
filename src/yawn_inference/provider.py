"""Local presets and service identity. No discovery requests or mutable registry."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from .capabilities import (
    ROUTELLM_MODELS,
    ModelCapabilities,
    default_url,
    endpoint_name,
    model_capabilities,
    openai_question_limit,
    restricted,
    service_identity,
)
from .errors import InferenceError

if TYPE_CHECKING:
    import httpx

    from .decisions import Decision, Evidence, Question
    from .files import OCRPage
    from .model import Completion, Delta, Prompt, Request
    from .search import SearchResult

    WebSearch = Callable[[httpx.AsyncClient, str, int], Awaitable[SearchResult]]
    Decider = Callable[
        [httpx.AsyncClient, str, Evidence, tuple[Question, ...]], Awaitable[Decision]
    ]

    OCRReader = Callable[[httpx.AsyncClient, str, bytes], Awaitable[Sequence[OCRPage]]]


@dataclass(frozen=True, slots=True)
class Provider:
    """Bind operations to one address, credential and revocable identity."""

    name: str
    identity: str = field(init=False, repr=False, compare=False)
    _endpoint: str | None = field(init=False, repr=False, compare=False)
    key: str = field(default="", repr=False)
    complete: Callable[[Prompt], Awaitable[Completion]] | None = field(
        default=None, repr=False, kw_only=True
    )
    stream: Callable[[Prompt], AsyncGenerator[Delta, None]] | None = field(
        default=None, repr=False, kw_only=True
    )
    auth_header: str | None = field(default=None, kw_only=True)
    base_url: str = field(default="", repr=False, kw_only=True)
    ocr: Literal["deepseek", "mistral"] | OCRReader | None = field(
        default=None, kw_only=True, repr=False
    )
    search: Literal["deepseek", "perplexity"] | WebSearch | None = field(
        default=None, kw_only=True, repr=False
    )
    fetch: Literal["deepseek"] | None = field(default=None, kw_only=True)
    decisions: Literal["openai", "openrouter"] | Decider | None = field(
        default=None, kw_only=True, repr=False
    )
    max_questions: int | None = field(default=None, kw_only=True)
    generation: ModelCapabilities | None = field(default=None, kw_only=True)
    owner: str = field(default="", repr=False, kw_only=True)
    proxy: str | None = field(default=None, repr=False, kw_only=True)
    current: Callable[[], Awaitable[bool]] | None = field(
        default=None, repr=False, kw_only=True
    )

    def __post_init__(self) -> None:
        url = (self.base_url or default_url(self.name)).rstrip("/")
        endpoint = endpoint_name(url) if url else None
        custom = self._external
        if not self.name.strip() or any(
            op is not None and not callable(op) for op in (self.complete, self.stream)
        ):
            raise ValueError("Invalid provider")
        if custom and (default_url(self.name) or endpoint):
            raise ValueError("Conflicting generation protocol")
        if self.generation and self.generation.protocol not in (
            (None, "compatible") if custom else ("compatible", "openai", "deepseek")
        ):
            raise ValueError("Conflicting generation protocol")
        if not url:
            if (
                not custom
                or self.proxy
                or self.auth_header
                or self.search
                or self.fetch
                or self.ocr
                or self.decisions
            ):
                raise ValueError("Expected a provider URL")
        else:
            parsed = urlsplit(url)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username is not None
                or parsed.query
                or parsed.fragment
                or (self.proxy is not None and not isinstance(self.proxy, str))
                or (self.proxy and parsed.scheme != "https")
                or (not custom and not self.key.strip())
            ):
                raise ValueError("Expected a provider, base URL and key")
        if self.auth_header is not None and (
            not self.key.strip()
            or not self.auth_header.strip()
            or default_url(self.name)
            or endpoint
            or (self.generation and not custom)
            or any(
                isinstance(op, str)
                for op in (self.decisions, self.search, self.fetch, self.ocr)
            )
        ):
            raise ValueError(
                "Custom authentication requires an independent HTTP binding"
            )
        if self.max_questions is not None and (
            type(self.max_questions) is not int or self.max_questions < 1
        ):
            raise ValueError("Invalid question limit")
        preset = {
            "openai": "openai",
            "openrouter": "openrouter",
            "routellm": "openai",
        }.get(self.name)
        protocol = self.decisions if self.decisions is not None else preset
        if protocol is None:
            if self.max_questions is not None or (
                self.generation and self.generation.decisions
            ):
                raise ValueError("Specify the Decisions protocol")
        else:
            required = "openai" if endpoint == "routellm" else endpoint
            if (
                protocol not in ("openai", "openrouter")
                and not callable(protocol)
                or (required and required != protocol)
                or (preset and preset != protocol)
            ):
                raise ValueError("Conflicting Decisions protocol")
        object.__setattr__(self, "decisions", protocol)
        if (
            self.search not in (None, "deepseek", "perplexity")
            and not callable(self.search)
        ) or self.fetch not in (
            None,
            "deepseek",
        ):
            raise ValueError("Invalid search or fetch protocol")
        if self.ocr is None and self.name in ("deepseek", "mistral"):
            object.__setattr__(self, "ocr", self.name)
        if self.ocr not in (None, "deepseek", "mistral") and not callable(self.ocr):
            raise ValueError("Invalid OCR protocol")
        if self.search is None and self.name in ("deepseek", "perplexity"):
            object.__setattr__(self, "search", self.name)
        if not self.fetch and self.name == "deepseek":
            object.__setattr__(self, "fetch", "deepseek")
        object.__setattr__(self, "_endpoint", endpoint)
        object.__setattr__(self, "base_url", url)
        # For independent protocols the name is the stable, versioned contract ID.
        scope = (
            repr((self.name, self.auth_header, url))
            if custom or self.auth_header
            else url
        )
        object.__setattr__(self, "identity", service_identity(scope, self.key))

    @property
    def _external(self) -> bool:
        return self.complete is not None or self.stream is not None

    @property
    def platform(self) -> Literal["openai", "deepseek"] | None:
        return self.name if self.name == "openai" or self.name == "deepseek" else None

    @property
    def _official(self) -> bool:
        return self.platform is not None and self.base_url == default_url(self.name)

    @property
    def _limited_decisions(self) -> bool:
        return self.name == "routellm" or self._endpoint == "routellm"

    @property
    def question_limit(self) -> int | None:
        if self.decisions == "openai":
            return openai_question_limit(self._limited_decisions, self.max_questions)
        return self.max_questions

    def _check_identity(self, identity: str) -> None:
        if identity != self.identity and (identity or not self._official):
            raise InferenceError("wrong_endpoint")

    def _resolve(self, model: str, *, responses: bool) -> ModelCapabilities:
        if self._external:
            profile = self.generation or ModelCapabilities()
            return replace(
                profile,
                protocol=None,
                functions=profile.functions or "disabled",
                decisions=self.decisions is not None and profile.decisions is not False,
            )
        if self.generation and self._endpoint not in ("openai", "deepseek"):
            caps = self.generation
        else:
            caps = model_capabilities(self.base_url, model, responses=responses)
            if self.generation:
                caps = restricted(caps, self.generation)
        if caps.decisions is False:
            return caps
        if self.decisions is None:
            supported = (
                None
                if self._can_generate and not self.platform and caps.decisions is None
                else False
            )
        elif self._limited_decisions:
            supported = model in ROUTELLM_MODELS
        elif self._endpoint == "openai":
            return caps
        else:
            supported = True
        return (
            caps if supported is caps.decisions else replace(caps, decisions=supported)
        )

    @property
    def _can_generate(self) -> bool:
        return (
            self._external
            or self.generation is not None
            or self.name
            in (
                "openai",
                "deepseek",
                "openrouter",
                "routellm",
            )
        )

    def route(
        self,
        model: str,
        *,
        api: Literal["chat", "responses"] | None = None,
        modalities: frozenset[str] = frozenset({"text"}),
        tools: bool = True,
        limits: ModelCapabilities | None = None,
    ) -> Route:
        return Route(
            model,
            api=api,
            modalities=modalities,
            tools=tools,
            provider=self,
            limits=limits,
        )

    def require_owner(self, owner: str) -> None:
        if not owner or self.owner != owner:
            raise InferenceError("wrong_owner")


@dataclass(frozen=True, slots=True)
class Route:
    model: str
    base_url: str = field(default="", repr=False)
    key: str = field(default="", repr=False)
    api: Literal["chat", "responses"] | None = None
    proxy: str | None = field(default=None, repr=False)
    modalities: frozenset[str] = frozenset({"text"})
    tools: bool = True
    provider: Provider | None = field(
        default=None, kw_only=True, repr=False, hash=False
    )
    limits: ModelCapabilities | None = field(default=None, kw_only=True)
    identity: str = field(init=False, repr=False, compare=False)
    capabilities: ModelCapabilities = field(init=False, repr=False, compare=False)
    _recovery_key: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Invalid model route")
        provider = self.provider
        if provider and provider._external:
            if self.api is not None:
                raise ValueError("Conflicting generation protocol")
        elif self.api is None:
            object.__setattr__(self, "api", "chat")
        elif self.api not in ("chat", "responses"):
            raise ValueError("Invalid model route")
        if provider:
            # Positional Route and dataclasses.replace still expose these fields.
            # A bound route only aliases the provider's immutable values.
            connection = self.base_url, self.key, self.proxy
            if connection != ("", "", None) and connection != (
                provider.base_url,
                provider.key,
                provider.proxy,
            ):
                raise ValueError("Rebind the route through its provider")
            object.__setattr__(self, "base_url", provider.base_url)
            object.__setattr__(self, "key", provider.key)
            object.__setattr__(self, "proxy", provider.proxy)
            caps = provider._resolve(self.model, responses=self.api == "responses")
        else:
            if (
                not isinstance(self.base_url, str)
                or not self.base_url.strip()
                or not isinstance(self.key, str)
                or not self.key.strip()
                or self.proxy is not None
                and not isinstance(self.proxy, str)
            ):
                raise ValueError("Invalid model route")
            caps = model_capabilities(
                self.base_url, self.model, responses=self.api == "responses"
            )
        object.__setattr__(self, "modalities", frozenset(self.modalities))
        if self.limits:
            caps = restricted(caps, self.limits)
        object.__setattr__(self, "capabilities", caps)
        object.__setattr__(
            self,
            "identity",
            provider.identity
            if provider
            else service_identity(self.base_url, self.key),
        )

    @property
    def recovery_key(self) -> str:
        if self._recovery_key:
            return self._recovery_key
        provider, caps = self.provider, self.capabilities
        # Store effective generation grants only. Decisions, background work and
        # connection lifetime do not change the meaning of a saved conversation.
        binding = (
            self.identity,
            provider.owner if provider else "",
            self.model,
            self.api,
            self.tools,
            sorted(self.modalities),
            (provider.complete is not None, provider.stream is not None)
            if provider and provider._external
            else not provider or provider._can_generate,
            bool(provider and provider.current is not None),
            caps.protocol,
            caps.image_input,
            caps.file_input,
            caps.audio_input,
            caps.video_input,
            caps.functions,
            caps.tool_search,
            sorted(caps.hosted or ()),
            caps.json_object,
            caps.json_schema,
            caps.thinking_top_p,
            caps.reasoning_none,
            caps.max_output_tokens,
            caps.context_window,
        )
        key = "v2:" + sha256(repr(binding).encode()).hexdigest()
        object.__setattr__(self, "_recovery_key", key)
        return key

    def _generation(self, request: Request, *, stream: bool = False) -> Request:
        if self.provider and not self.provider._can_generate:
            raise InferenceError("unsupported_generation")
        if self.provider and self.provider._external:
            if stream and self.provider.stream is None:
                raise InferenceError("unsupported_stream")
            if not stream and self.provider.complete is None:
                raise InferenceError("unsupported_generation")
        caps = self.capabilities
        # Only a resolved route has the effective permissions for the selected API.
        if self.api and request.response_format:
            fmt = request.response_format.get("type")
            if (fmt == "json_schema" and caps.json_schema is False) or (
                fmt == "json_object" and caps.json_object is False
            ):
                raise InferenceError("unsupported_format")
        if (
            caps.max_output_tokens
            and request.max_tokens
            and request.max_tokens > caps.max_output_tokens
        ):
            raise InferenceError("output_limit")
        # An explicit ceiling applies equally at service and route scope.
        profile = self.provider.generation if self.provider else None
        if request.max_tokens is None and (
            self.limits
            and self.limits.max_output_tokens
            or profile
            and profile.max_output_tokens
        ):
            request = replace(request, max_tokens=caps.max_output_tokens)
        if (
            caps.context_window
            and request.input_reserve + (request.max_tokens or 1) > caps.context_window
        ):
            raise InferenceError("context_limit")
        return request
