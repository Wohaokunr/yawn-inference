"""Features of a particular endpoint, protocol and model. None means unknown."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Any, Literal
from urllib.parse import urlsplit

BACKGROUND_MAX_TOKENS = 128000
BACKGROUND_WINDOWS = frozenset({"soonest", "2h", "8h"})
_REASONING_MODELS = frozenset(
    {
        "gpt-6.3-astra",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
    }
)
# Shared release cohort. Each operation can add or exclude models independently.
BACKGROUND_MODELS = _REASONING_MODELS
BATCH_MODELS = _REASONING_MODELS
# A model name prefix is not a grant. In particular, specialized and retired variants differ.
_TOOL_MODELS = _REASONING_MODELS | {"gpt-5.4", "gpt-5.4-mini", "gpt-5.5"}
_TEXT_MODELS = _REASONING_MODELS | {
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.5",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-5.1",
    "gpt-5.2",
}
_FLASH = {"deepseek-flash", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"}
_LEGACY_TEXT = re.compile(
    r"^(?:.*/)?(?:deepseek-(?:chat|reasoner|coder)|mimo-v2(?:\.5)?-(?:pro|flash))(?:[-_:.].*)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    image_input: bool | None = None
    file_input: bool | None = None
    # Legacy codec hint only. Directly bound operations use no wire protocol tag.
    protocol: str | None = "compatible"
    thinking_top_p: bool = False
    json_object: bool | None = None
    max_output_tokens: int | None = None
    context_window: int | None = None
    json_schema: bool | None = None
    decisions: bool | None = None
    audio_input: bool | None = None
    video_input: bool | None = None
    hosted: frozenset[str] | None = None
    tool_search: Literal["client", "both", "none"] | None = None
    functions: Literal["enabled", "disabled", "non_reasoning"] | None = None
    reasoning_none: bool | None = None
    background_windows: frozenset[str] | None = None

    def __post_init__(self) -> None:
        for value in (self.max_output_tokens, self.context_window):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("Invalid token ceiling")
        if self.hosted is not None:
            object.__setattr__(self, "hosted", frozenset(self.hosted))
        if self.background_windows is not None:
            object.__setattr__(
                self, "background_windows", frozenset(self.background_windows)
            )

    def output_format(
        self, schema: dict[str, Any], *, strict: bool
    ) -> dict[str, Any] | None:
        """Legacy native projection. Independent protocols receive the schema as supplied."""
        from .openai import output_format

        return output_format(self, schema, strict=strict)


def service_identity(url: str, key: str) -> str:
    """Opaque local binding for records, independent of the application owner."""
    return sha256(repr((url.rstrip("/"), key)).encode()).hexdigest()


# The first path is the preset. Other accepted paths do not change record ownership.
_SERVICES = (
    ("openai", "api.openai.com", ("/v1", "")),
    ("deepseek", "api.deepseek.com", ("", "/v1", "/beta")),
    ("openrouter", "openrouter.ai", ("/api/v1",)),
    ("perplexity", "api.perplexity.ai", ("", "/v1")),
    ("mistral", "api.mistral.ai", ("/v1", "")),
    ("routellm", "routellm.abacus.ai", ("/v1", "")),
)
ROUTELLM_MODELS = frozenset({"gpt-6-luna", "jev-latest"})


def default_url(name: str) -> str:
    for preset, host, paths in _SERVICES:
        if preset == name:
            return f"https://{host}{paths[0]}"
    return ""


def endpoint_name(base_url: str) -> str | None:
    url = urlsplit(base_url)
    if url.scheme != "https" or url.query or url.fragment:
        return None
    address = url.netloc.lower().removesuffix(":443")
    path = url.path.rstrip("/")
    for name, host, paths in _SERVICES:
        if address == host and path in paths:
            return name
    return None


def openai_question_limit(limited: bool, maximum: int | None = None) -> int:
    return min(maximum or 400, 10 if limited else 400)


def model_capabilities(
    base_url: str, model: str, *, responses: bool = False
) -> ModelCapabilities:
    endpoint = endpoint_name(base_url)
    if endpoint == "deepseek" and (model in _FLASH or model == "deepseek-v4-pro"):
        flash = model in _FLASH
        tools = (
            {"deepseek_web_search", "deepseek_read_url"}
            if model == "deepseek-flash"
            else ({"web_search"} if responses and not flash else set())
        )
        return ModelCapabilities(
            image_input=flash,
            file_input=flash,
            protocol="deepseek",
            thinking_top_p=flash,
            json_object=True,
            max_output_tokens=393216,
            context_window=1048576,
            json_schema=responses,
            decisions=False,
            audio_input=False,
            video_input=False,
            hosted=frozenset(tools),
            tool_search="client" if model == "deepseek-flash" and responses else "none",
            functions="enabled",
            reasoning_none=True,
            background_windows=frozenset(),
        )
    if endpoint == "openai":
        if model == "gpt-audio-1.5" and not responses:
            return ModelCapabilities(
                protocol="openai",
                image_input=False,
                audio_input=True,
                video_input=False,
                file_input=False,
                json_schema=False,
                decisions=False,
                functions="enabled",
                hosted=frozenset(),
            )
        if model not in _TEXT_MODELS:
            return ModelCapabilities(protocol="openai")
        astra = model == "gpt-6.3-astra"
        luna = model == "gpt-6-luna"
        supports_tools = model in _TOOL_MODELS
        reasoning = model in _REASONING_MODELS
        tools = (
            {"web_search", "file_search", "image_generation", "code_interpreter"}
            if responses and supports_tools
            else set()
        )
        if astra and responses:
            tools.add("video_read")
        return ModelCapabilities(
            protocol="openai",
            image_input=True,
            file_input=True,
            json_object=True,
            json_schema=True,
            decisions=luna,
            audio_input=astra and responses,
            video_input=astra and responses,
            hosted=frozenset(tools) if supports_tools or not responses else None,
            tool_search="both" if responses and supports_tools else "none",
            functions=(
                "enabled"
                if responses or not reasoning
                else "non_reasoning"
                if luna
                else "disabled"
            ),
            reasoning_none=model
            not in {"gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol"}
            if reasoning
            else None,
            background_windows=BACKGROUND_WINDOWS
            if responses and model in BACKGROUND_MODELS
            else None,
            context_window=1050000 if reasoning else None,
            max_output_tokens=BACKGROUND_MAX_TOKENS if reasoning else None,
        )
    if endpoint == "routellm":
        return ModelCapabilities(decisions=model in ROUTELLM_MODELS)
    return ModelCapabilities(
        image_input=False if _LEGACY_TEXT.match(model.strip()) else None,
        decisions=False if endpoint in ("deepseek", "perplexity", "mistral") else None,
    )


def restricted(caps: ModelCapabilities, limits: ModelCapabilities) -> ModelCapabilities:
    """Limits may narrow a verified capability but never grant it."""
    if limits.protocol not in (None, "compatible", caps.protocol):
        raise ValueError("Conflicting generation protocol")
    changes: dict[str, Any] = {}
    for name in (
        "image_input",
        "file_input",
        "audio_input",
        "video_input",
        "json_schema",
        "json_object",
        "decisions",
        "reasoning_none",
    ):
        if getattr(limits, name) is False:
            changes[name] = False
    for name in ("max_output_tokens", "context_window"):
        limit = getattr(limits, name)
        if limit is not None:
            changes[name] = min(getattr(caps, name) or limit, limit)
    for name in ("hosted", "background_windows"):
        allowed = getattr(limits, name)
        if allowed is not None:
            changes[name] = (getattr(caps, name) or frozenset()) & allowed
    for name, order in (
        ("functions", ("disabled", "non_reasoning", "enabled")),
        ("tool_search", ("none", "client", "both")),
    ):
        limit = getattr(limits, name)
        value = getattr(caps, name)
        if limit is not None and order.index(limit) < order.index(value or order[-1]):
            changes[name] = limit if value or name == "functions" else "none"
    return replace(caps, **changes)
