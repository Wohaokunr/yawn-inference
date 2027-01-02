"""Responses tool search. Rebuild every loaded definition from the current grant."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from typing import Any

from .content import Discovery, Part
from .errors import InferenceError
from .model import Completion
from .usage import _usage_value as get

_SEARCH = {
    "type": "tool_search",
    "execution": "client",
    "description": "Find tools by a short substring of their name or description.",
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
}


def supply_tools(result: Completion, names: tuple[str, ...]) -> Completion:
    from .openai import _ResponseReplay

    item = result.lookup
    state = result.continuation
    if (
        not item
        or not isinstance(state, _ResponseReplay)
        or not isinstance(names, tuple)
        or len(names) != len(set(names))
        or any(not isinstance(n, str) or not n for n in names)
    ):
        raise InferenceError("invalid_tool_search")
    row = {
        "type": "tool_search_output",
        "execution": "client",
        "call_id": item.call_id,
        "status": "completed",
        "_names": names,
    }
    return replace(
        result,
        parts=tuple(
            replace(item, loaded=names) if p is item else p for p in result.parts
        ),
        continuation=replace(state, output=[*state.output, row]),
    )


def encode_search(args: dict[str, Any], execution: str, *, native: bool) -> None:
    tools = args["tools"]
    functions = {t["name"]: t for t in tools if t["type"] == "function"}
    others = [t for t in tools if t["type"] != "function"]
    if not functions or len(others) + len(functions) != len(tools):
        raise InferenceError("invalid_tool_catalog")
    if execution == "client":
        args["tools"] = [*others, deepcopy(_SEARCH)]
        if not native:
            args["parallel_tool_calls"] = False
    else:
        args["tools"] = [
            *others,
            *({**t, "defer_loading": True} for t in functions.values()),
            {"type": "tool_search", "execution": "server"},
        ]
    loaded: set[str] = set()
    calls: set[str] = set()
    for i, item in enumerate(args["input"]):
        kind = item.get("type")
        if kind not in ("tool_search_call", "tool_search_output"):
            continue
        if item["execution"] != execution:
            raise InferenceError("changed_tool_search")
        call_id = item.get("call_id")
        if kind == "tool_search_call":
            if execution == "client":
                if not call_id or call_id in calls:
                    raise InferenceError("duplicate_tool_search")
                calls.add(call_id)
            if native:
                args["input"][i] = {
                    k: item[k] for k in ("type", "execution", "call_id", "arguments")
                }
            continue
        names = item.get("_names")
        if not isinstance(names, tuple) or not set(names) <= functions.keys():
            raise InferenceError("revoked")
        if execution == "client" and call_id not in calls:
            raise InferenceError("invalid_tool_search")
        resolved = [
            functions[n] if native else {**functions[n], "defer_loading": True}
            for n in names
            if n not in loaded or execution == "server"
        ]
        # The adapter may keep registered schemas as immutable JSON until selected.
        for tool in resolved:
            if isinstance(schema := tool.get("parameters"), str):
                try:
                    parsed = json.loads(schema)
                except ValueError:
                    raise InferenceError("invalid_tool_catalog") from None
                if not isinstance(parsed, dict):
                    raise InferenceError("invalid_tool_catalog")
                tool["parameters"] = parsed
        loaded.update(names)
        result = {k: v for k, v in item.items() if k != "_names"}
        if native:
            result = {k: item[k] for k in ("type", "call_id", "execution")}
        args["input"][i] = {**result, "tools": resolved}


def parse_search(item: Any, parts: list[Part], usage: dict[str, int]) -> None:
    execution = get(item, "execution")
    call_id = get(item, "call_id")
    if get(item, "status") != "completed" or execution not in ("client", "server"):
        raise InferenceError("invalid_tool_search")
    if get(item, "type") == "tool_search_call":
        if execution == "client":
            args = get(item, "arguments")
            if (
                not isinstance(call_id, str)
                or not call_id
                or not isinstance(args, dict)
                or set(args) != {"query"}
                or not isinstance(query := args["query"], str)
                or not query.strip()
                or len(query) > 128
            ):
                raise InferenceError("invalid_tool_search")
            if any(isinstance(p, Discovery) for p in parts):
                raise InferenceError("duplicate_tool_search")
            parts.append(Discovery("client", call_id, query))
        else:
            if call_id is not None:
                raise InferenceError("invalid_tool_search")
            parts.append(Discovery("server"))
        usage["tool_searches"] = usage.get("tool_searches", 0) + 1
        return
    if (
        execution != "server"
        or call_id is not None
        or not parts
        or not isinstance(parts[-1], Discovery)
        or parts[-1].execution != "server"
        or parts[-1].loaded is not None
    ):
        raise InferenceError("invalid_tool_search")
    parts[-1] = replace(parts[-1], loaded=_names(item))


def _names(item: Any) -> tuple[str, ...]:
    names = []
    rows = get(item, "tools")
    if not isinstance(rows, list):
        raise InferenceError("invalid_tool_search")
    for tool in rows:
        name = get(tool, "name")
        if (
            get(tool, "type") != "function"
            or not isinstance(name, str)
            or not name
            or name in names
        ):
            raise InferenceError("invalid_tool_search")
        names.append(name)
    return tuple(names)


def replay_item(item: Any) -> dict[str, Any]:
    if item.type == "tool_search_output":
        return {
            "type": item.type,
            "execution": "server",
            "status": "completed",
            "_names": _names(item),
        }
    return item.model_dump(mode="json", exclude_none=True)


def verify_search(
    execution: str | None, params: dict[str, Any], parts: tuple[Part, ...]
) -> None:
    from .content import Invocation

    if not execution:
        if any(isinstance(p, Discovery) for p in parts):
            raise InferenceError("unrequested_tool")
        return
    allowed = {t["name"] for t in params["tools"] if t["type"] == "function"}
    loaded = {
        t["name"]
        for item in params["input"]
        if item.get("type") == "tool_search_output"
        for t in item["tools"]
    }
    prior = {item.get("call_id") for item in params["input"] if item.get("call_id")}
    for part in parts:
        if isinstance(part, Discovery):
            if part.execution != execution or (part.call_id and part.call_id in prior):
                raise InferenceError("invalid_tool_search")
            if execution == "server":
                if part.loaded is None or not set(part.loaded) <= allowed:
                    raise InferenceError("invalid_tool_search")
                loaded.update(part.loaded)
        elif isinstance(part, Invocation) and part.name not in loaded:
            raise InferenceError("tool_not_loaded")
