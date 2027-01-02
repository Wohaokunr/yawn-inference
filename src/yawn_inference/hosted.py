"""Server tools are grants attached to a request, never local actions."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Literal

from .capabilities import ModelCapabilities
from .errors import InferenceError


@dataclass(frozen=True, slots=True)
class HostedTool:
    """Capture only the authorized definition. Callbacks stay in memory."""

    name: str
    _params: str = field(default="{}", repr=False)
    owner: str = field(default="", repr=False)
    current: Callable[[], Awaitable[bool]] | None = field(
        default=None, repr=False, compare=False
    )

    _identity: str = field(default="", repr=False, kw_only=True)
    _files: frozenset[str] = field(default=frozenset(), repr=False)

    @property
    def recovery_key(self) -> str:
        definition = json.dumps(self.encode(), sort_keys=True, separators=(",", ":"))
        grant = (
            definition,
            self.owner,
            self._identity,
            sorted(self._files),
            self.current is not None,
        )
        return sha256(repr(grant).encode()).hexdigest()

    def encode(self) -> dict[str, Any]:
        if self.name == "function":
            raise InferenceError("invalid_tool")
        if self.name in {"file_search", "code_interpreter"} and (
            not self.owner
            or self.current is None
            or (self.name == "file_search" and not self._files)
        ):
            raise InferenceError("unscoped_tool")
        return {**json.loads(self._params), "type": self.name}


def web_search(
    kind: Literal[
        "web_search", "deepseek_web_search", "deepseek_read_url"
    ] = "web_search",
    *,
    images: int | None = None,
    allowed_domains: tuple[str, ...] = (),
) -> HostedTool:
    """OpenAI images are an explicit search mode. Flash determines modality from input."""
    options: dict[str, Any] = {}
    if images is not None:
        if type(images) is not int or images < 1:
            raise ValueError("Expected a positive image count")
        options.update(
            search_content_types=["image", "text"],
            image_settings={"max_results": images, "caption": True},
        )
    if allowed_domains:
        if len(allowed_domains) > 100 or any(
            not re.fullmatch(r"[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+", domain)
            for domain in allowed_domains
        ):
            raise ValueError("Expected bare domains")
        options["filters"] = {"allowed_domains": list(allowed_domains)}
    if kind != "web_search" and options:
        raise InferenceError("unsupported_search_options")
    return HostedTool(kind, json.dumps(options))


def check_tools(
    params: dict[str, Any],
    capabilities: ModelCapabilities | None,
    *,
    responses: bool,
    grants: int,
) -> None:
    hosted = set()
    raw_count = len(params["tools"]) - grants
    for index, tool in enumerate(params["tools"]):
        kind = tool.get("type")
        if kind == "function":
            function = tool.get("function")
            if responses and (
                not isinstance(function, dict)
                or "type" in function
                or (
                    isinstance(function.get("parameters"), str)
                    and params.get("_search") != "client"
                )
            ):
                raise InferenceError("invalid_tool")
            continue
        if index < raw_count and kind in {"file_search", "code_interpreter"}:
            raise InferenceError("unscoped_tool")
        if (
            kind == "video_read"
            or kind in hosted
            or not capabilities
            or not capabilities.hosted
            or kind not in capabilities.hosted
        ):
            raise InferenceError("unsupported_tool")
        hosted.add(kind)
        if kind == "image_generation":
            if tool.get("partial_images") and not params.get("stream"):
                raise InferenceError("previews_require_stream")
            if tool.get("action") == "edit" and not any(
                isinstance(m.get("content"), list)
                and any(
                    p.get("type") in ("input_image", "image_url") for p in m["content"]
                )
                for m in params["messages"]
            ):
                raise InferenceError("missing_image")
        if capabilities.protocol == "deepseek" and set(tool) != {"type"}:
            raise InferenceError("unsupported_search_options")
    if not hosted:
        return
    if capabilities and capabilities.protocol == "deepseek":
        if params.get("tool_choice") not in ("auto", "none", None):
            raise InferenceError("cannot_force_search")
        if hosted.intersection({"deepseek_web_search", "deepseek_read_url"}):
            if params.get("_search"):
                raise InferenceError("unsupported_tool_search")
            extras = params.get("extra_body", {})
            if params.get("response_format", {}).get("type", "text") != "text" or set(
                extras
            ).intersection({"logprobs", "top_logprobs", "web_search_options"}):
                raise InferenceError("conflicting_search_options")
    elif not responses:
        raise InferenceError("unsupported_tool")


def includes(tools: list[dict[str, Any]]) -> list[str]:
    result = ["reasoning.encrypted_content"]
    for tool in tools:
        if tool["type"] == "web_search":
            result.extend(["web_search_call.action.sources", "web_search_call.results"])
        elif tool["type"] == "file_search":
            result.append("file_search_call.results")
        elif tool["type"] == "code_interpreter":
            result.append("code_interpreter_call.outputs")
    return result
