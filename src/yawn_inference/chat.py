"""Compatibility boundary for dictionary requests and native chat transcripts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .content import Invocation, Media, Text, Tool, Turn
from .errors import InferenceError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .model import Request

_MEDIA = {
    "input_audio": "audio",
    "file": "file",
    "input_file": "file",
    "input_image": "image",
    "image_url": "image",
    "input_video": "video",
    "input_video_reference": "video",
}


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


@dataclass(frozen=True, slots=True, repr=False)
class ChatReplay:
    scope: str
    reasoning_content: str
    text: str = ""
    calls: tuple[Invocation, ...] = ()
    server_calls: tuple[dict[str, Any], ...] = ()


def media_kinds(message: dict[str, Any]) -> set[str] | None:
    if not isinstance(message.get("content"), list) and "output" not in message:
        return None
    kinds: set[str] = set()
    for content in (message.get("content"), message.get("output")):
        if isinstance(content, list):
            kinds.update(
                _MEDIA[p["type"]]
                for p in content
                if isinstance(p, dict) and p.get("type") in _MEDIA
            )
    return kinds


def is_hosted(tool: dict[str, Any]) -> bool:
    return tool.get("type") != "function"


def tool_name(tool: dict[str, Any]) -> str:
    fn = tool.get("function")
    return fn.get("name", "") if isinstance(fn, dict) and not is_hosted(tool) else ""


def accepts_empty(tool: dict[str, Any], name: str) -> bool:
    """Older services can omit arguments for a parameterless native tool."""
    if tool_name(tool) != name:
        return False
    params = tool["function"].get("parameters", {})
    return isinstance(params, dict) and not params.get("required")


def function(tool: dict[str, Any]) -> Tool:
    name = tool_name(tool)
    if not name or set(tool) - {"type", "function"}:
        raise InferenceError("unsupported_tool")
    fn = tool["function"]
    if set(fn) - {"name", "description", "parameters"}:
        raise InferenceError("unsupported_tool")
    return Tool(name, fn.get("description", ""), fn.get("parameters", {}))


def _read_part(part: dict[str, Any]) -> Text | Media:
    kind = part.get("type")
    if kind in ("text", "input_text", "output_text") and set(part) == {"type", "text"}:
        return Text(part["text"])
    if kind in ("image_url", "input_image") and set(part) == {"type", "image_url"}:
        image = part["image_url"]
        if isinstance(image, dict) and set(image) == {"url"}:
            image = image["url"]
        if isinstance(image, str):
            return Media("image", image)
    if kind == "input_audio" and set(part) == {"type", "input_audio"}:
        audio = part["input_audio"]
        if not set(audio) - {"data", "format", "sample_rate"}:
            return Media(
                "audio", audio["data"], audio["format"], audio.get("sample_rate")
            )
    raise InferenceError("unsupported_native_options")


def read_turn(message: dict[str, Any]) -> Turn:
    """Accept only the portable subset. Never forward private attributes."""
    if hasattr(message, "state"):
        raise InferenceError("wrong_continuation")
    if set(message) - {"role", "content", "tool_calls", "tool_call_id"}:
        raise InferenceError("unsupported_native_options")
    role, content = message["role"], message.get("content") or ""
    calls = message.get("tool_calls") or ()
    if calls or isinstance(content, list):
        parts: list[Text | Media | Invocation] = (
            [_read_part(p) for p in content]
            if isinstance(content, list)
            else [Text(content)]
            if content
            else []
        )
        for item in calls:
            if item.get("type") != "function" or set(item) - {"id", "type", "function"}:
                raise InferenceError("unsupported_tool")
            fn = item["function"]
            if set(fn) != {"name", "arguments"}:
                raise InferenceError("unsupported_tool")
            parts.append(Invocation(item["id"], fn["name"], fn["arguments"]))
        content = tuple(parts)
    return Turn(role, content, message.get("tool_call_id", ""))


def _part(item: Text | Media) -> dict[str, Any]:
    if isinstance(item, Text):
        return {"type": "text", "text": item.text}
    source = item.source
    if item.kind == "video":
        raise InferenceError("unsupported_modality")
    if not isinstance(source, (str, bytes)):
        return source.part(item.kind, sample_rate=item.sample_rate)
    if isinstance(source, bytes):
        from base64 import b64encode

        source = b64encode(source).decode("ascii")
        if item.kind == "image" and item.format:
            source = f"data:image/{item.format};base64,{source}"
        elif item.kind != "audio":
            raise InferenceError("unsupported_modality")
    if item.kind == "image":
        return {"type": "image_url", "image_url": {"url": source}}
    if item.kind == "file":
        return {"type": "file", "file": {"file_id": source}}
    audio: dict[str, Any] = {"data": source, "format": item.format}
    if item.sample_rate is not None:
        audio["sample_rate"] = item.sample_rate
    return {"type": "input_audio", "input_audio": audio}


def message(
    turn: Turn | dict[str, Any], include_reasoning: bool = False
) -> dict[str, Any]:
    if isinstance(turn, dict):
        return turn
    if turn.continuation is not None:
        from .model import _State

        if isinstance(turn.continuation, _State):
            raise InferenceError("wrong_continuation")
    if turn.role == "assistant" and (
        turn.continuation is not None or not isinstance(turn.content, str)
    ):
        if any(isinstance(p, Media) for p in turn.parts):
            raise InferenceError("unsupported_media_role")
        return assistant_payload(
            turn.text,
            (
                (p.id, p.name, p.arguments)
                for p in turn.parts
                if isinstance(p, Invocation)
            ),
            continuation=turn.continuation,
            include_reasoning=include_reasoning,
        )
    content = turn.content
    return {
        "role": turn.role,
        "content": content
        if isinstance(content, str)
        else [_part(p) for p in content if not isinstance(p, Invocation)],
        **({"tool_call_id": turn.call_id} if turn.call_id else {}),
    }


def declaration(tool: Tool | dict[str, Any]) -> dict[str, Any]:
    if isinstance(tool, dict):
        return tool
    return function_tool(tool.name, tool.description, tool.parameters)


def function_tool(
    name: str, description: str, parameters: dict[str, Any] | str
) -> dict[str, Any]:
    """Native client-side discovery may defer loading JSON until a tool is selected."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def choice(value: str | Tool | dict[str, Any] | None) -> str | dict[str, Any] | None:
    return (
        {"type": "function", "function": {"name": value.name}}
        if isinstance(value, Tool)
        else value
    )


def chat_request(request: Request, *, include_reasoning: bool = False) -> Request:
    """Compatibility projection for existing native transcript consumers."""
    if not (
        any(isinstance(t, Turn) for t in request.messages)
        or any(isinstance(t, Tool) for t in request.tools)
        or isinstance(request.tool_choice, Tool)
    ):
        return request
    return replace(
        request,
        messages=tuple(message(t, include_reasoning) for t in request.messages),
        tools=tuple(declaration(t) for t in request.tools),
        tool_choice=choice(request.tool_choice),
    )
