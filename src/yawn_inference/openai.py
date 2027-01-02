"""OpenAI 协议边界。应用只保留一种回合格式，Responses 无状态续接。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .chat import ChatReplay, assistant_payload
from .content import Part, VideoEvidence
from .errors import InferenceError
from .model import Completion, Invocation
from .outputs import hosted_parts, text_parts

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openai.types.responses import Response

    from .capabilities import ModelCapabilities
    from .decisions import Answer, Evidence, Question


@dataclass(frozen=True, slots=True, repr=False)
class _ResponseReplay:
    scope: str
    output: list[dict[str, Any]]
    text: str
    calls: tuple[Invocation, ...]


def output_format(
    caps: ModelCapabilities, schema: dict[str, Any], *, strict: bool
) -> dict[str, Any] | None:
    if caps.json_schema:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": True,
                "schema": _closed_schema(schema),
            },
        }
    if strict:
        raise InferenceError("unsupported_format")
    return {"type": "json_object"} if caps.json_object else None


def _closed_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Project the dataclass subset. Defaults remain local to the Python decoder."""
    properties = enum_values = characters = 0

    def visit(item: dict[str, Any], depth: int) -> dict[str, Any]:
        nonlocal properties, enum_values, characters
        out = {k: v for k, v in item.items() if k != "default"}
        if depth > 10:
            raise InferenceError("schema_limit")
        if "properties" in out:
            fields = out["properties"]
            properties += len(fields)
            characters += sum(map(len, fields))
            out.update(
                properties={k: visit(v, depth + 1) for k, v in fields.items()},
                required=list(fields),
                additionalProperties=False,
            )
        if "items" in out:
            out["items"] = visit(out["items"], depth + 1)
        if "enum" in out:
            values = out["enum"]
            size = sum(len(v) for v in values if isinstance(v, str))
            if len(values) > 250 and size > 15000:
                raise InferenceError("schema_limit")
            enum_values += len(values)
            characters += size
        return out

    result = visit(schema, 1)
    if properties > 5000 or characters > 120000 or enum_values > 1000:
        raise InferenceError("schema_limit")
    return result


class _AssistantTurn(dict[str, Any]):
    """回放项不属于消息字段，不能进聊天存储、Trace 或另一种协议。"""

    state: ChatReplay | _ResponseReplay

    def matches(self, scope: str) -> bool:
        """A compacted or edited public turn supersedes its private wire state."""
        state = self.state
        calls = self.get("tool_calls") or ()
        return (
            state.scope == scope
            and self.get("role") == "assistant"
            and (self.get("content") or "") == state.text
            and len(calls) == len(state.calls)
            and all(
                call["id"] == original.id
                and call["function"]["name"] == original.name
                and call["function"]["arguments"] == original.arguments
                for call, original in zip(calls, state.calls)
            )
        )


def assistant_turn(
    message: object, payload: dict[str, Any], *, include_reasoning: bool = False
) -> dict[str, Any]:
    if isinstance(message, (ChatReplay, _ResponseReplay)):
        # Low-level native replay can supply only a role and no call projection.
        if message.calls and not payload.get("content") and "tool_calls" not in payload:
            payload = assistant_payload(
                message.text, ((c.id, c.name, c.arguments) for c in message.calls)
            )
        turn = _AssistantTurn(payload)
        turn.state = message
        return turn if turn.matches(message.scope) else payload
    if include_reasoning and isinstance(
        reasoning := getattr(message, "reasoning_content", None), str
    ):
        return {**payload, "reasoning_content": reasoning}
    return payload


def chat_messages(
    messages: Sequence[Any], *, scope: str, replay: bool
) -> list[dict[str, Any]]:
    """Materialize private history only at dispatch, for the originating route."""
    result = []
    for msg in messages:
        if isinstance(msg, _AssistantTurn):
            state = msg.state
            if replay and isinstance(state, ChatReplay) and msg.matches(scope):
                msg = {**msg, "reasoning_content": state.reasoning_content}
                if state.server_calls:
                    msg["server_tool_calls"] = list(state.server_calls)
            else:
                msg = dict(msg)
        result.append(msg)
    return result


def _part(part: dict[str, Any]) -> dict[str, Any]:
    kind = part["type"]
    boundary = (
        {"prompt_cache_breakpoint": part["prompt_cache_breakpoint"]}
        if "prompt_cache_breakpoint" in part
        else {}
    )
    if kind == "text":
        return {"type": "input_text", "text": part["text"], **boundary}
    if kind == "image_url":
        image = part["image_url"]
        return {
            "type": "input_image",
            "image_url": image["url"],
            "detail": image.get("detail", "auto"),
            **boundary,
        }
    if kind == "file":
        return {**part.get("file", part), "type": "input_file"}
    return part


def input_items(messages: Sequence[Any], *, scope: str = "") -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for msg in messages:
        if (
            isinstance(msg, _AssistantTurn)
            and isinstance(msg.state, _ResponseReplay)
            and msg.matches(scope)
        ):
            items.extend(msg.state.output)
            continue
        role, content = msg["role"], msg.get("content")
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": [_part(p) for p in content]
                    if isinstance(content, list)
                    else content or "",
                }
            )
            continue
        if content:
            items.append(
                {
                    "role": role,
                    "content": [_part(p) for p in content]
                    if isinstance(content, list)
                    else content,
                }
            )
        for call in msg.get("tool_calls") or ():
            items.append(
                {
                    "type": "function_call",
                    "call_id": call["id"],
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                }
            )
    return items


def prefix_key(
    task: str, model: str, messages: Sequence[Any], *, settings: dict[str, Any]
) -> str:
    """按实际工具、推理档和输出约束路由，不含用户输入、媒体或工具结果。"""

    head = (
        messages[0]
        if messages and messages[0].get("role") in {"system", "developer"}
        else None
    )
    prefix = {
        key: settings[key] for key in ("tools", "text", "reasoning") if key in settings
    }
    raw = json.dumps(
        [task, model, head, prefix], ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def response_args(
    task: str, params: dict[str, Any], *, scope: str = "", native: bool = False
) -> dict[str, Any]:
    """将 Chat 消息、工具、输出约束转换成 Responses 的公开字段。"""

    model, messages = params["model"], params["messages"]
    args: dict[str, Any] = {
        "model": model,
        "input": input_items(messages, scope=scope),
        "stream": params.get("stream", False),
    }
    if params.get("extra_body"):
        args["extra_body"] = params["extra_body"]
    if not native:
        args["store"] = False
    else:
        # Native Responses accepts plaintext reasoning content on tool turns only.
        args["input"] = [
            {"type": "reasoning", "content": item["content"]}
            if item.get("type") == "reasoning"
            else item
            for item in args["input"]
            if item.get("type") != "reasoning"
            or (params.get("tools") and item.get("content"))
        ]
    if "max_tokens" in params:
        args["max_output_tokens"] = params["max_tokens"]
    if "reasoning_effort" in params:
        args["reasoning"] = {"effort": params["reasoning_effort"]}
    # 未显式关闭推理的模型可能默认开启推理并拒绝采样参数。
    if "temperature" in params:
        if params.get("reasoning_effort") == "none":
            args["temperature"] = params["temperature"]
        else:
            warnings.warn(
                "Responses omitted temperature. Only set it with reasoning_effort='none' on a compatible model.",
                stacklevel=2,
            )
    if fmt := params.get("response_format"):
        args["text"] = {
            "format": (
                {"type": "json_schema", **fmt["json_schema"]}
                if fmt["type"] == "json_schema"
                else fmt
            )
        }
    if tools := params.get("tools"):
        from .hosted import includes

        args["tools"] = [
            {"type": "function", "strict": False, **tool["function"]}
            if tool.get("type") == "function"
            else tool
            for tool in tools
        ]
        if params.get("_search"):
            from .discovery import encode_search

            encode_search(args, params["_search"], native=native)
        if not native:
            args["include"] = includes(tools)
        if choice := params.get("tool_choice"):
            args["tool_choice"] = (
                {"type": "function", "name": choice["function"]["name"]}
                if isinstance(choice, dict)
                else choice
            )
    if not native:
        args["prompt_cache_key"] = prefix_key(task, model, messages, settings=args)
    return args


def response_completion(
    response: Response,
    usage: dict[str, int],
    *,
    scope: str = "",
    replay_text: bool = False,
    video: dict[str, VideoEvidence] | None = None,
) -> Completion:
    """一次性转换输出。截断、拒答和失败都不能执行半截的工具调用。"""

    if getattr(response, "error", None) or response.status not in {
        "completed",
        "incomplete",
        None,
    }:
        raise InferenceError("server" if response.status == "failed" else "incomplete")
    calls = []
    texts = []
    parts: list[Part] = []
    refused = False
    partial = response.status == "incomplete" or response.incomplete_details is not None
    seen: set[str] = set()
    for item in response.output:
        if getattr(item, "status", None) in {"in_progress", "incomplete"}:
            partial = True
        if item.type == "function_call" and not partial:
            calls.append(Invocation(item.call_id, item.name, item.arguments))
            parts.append(calls[-1])
        elif item.type == "video_read_call" and video is not None:
            parts.append(video[item.call_id])
        elif item.type in {"tool_search_call", "tool_search_output"}:
            from .discovery import parse_search

            parse_search(item, parts, usage)
        elif item.type in {
            "web_search_call",
            "code_interpreter_call",
            "image_generation_call",
            "file_search_call",
        }:
            parts.extend(hosted_parts(item, seen, usage, native=replay_text))
        elif item.type == "message":
            for part in item.content:
                if part.type == "output_text":
                    texts.append(part.text)
                    parts.extend(
                        text_parts(part.text, getattr(part, "annotations", None))
                    )
                elif part.type == "refusal":
                    refused = True
    if partial or refused:
        why = getattr(response.incomplete_details, "reason", None)
        if refused or why == "content_filter":
            return Completion(finish="content_filter", usage=usage)
        if why not in {"max_output_tokens", "max_messages"}:
            raise InferenceError("incomplete")
        return Completion(finish="length", usage=usage)
    finish = "tool_calls" if calls else "stop"
    text, batch = "".join(texts), tuple(calls)
    replay = None
    if calls or replay_text or usage.get("tool_searches"):
        from .content import Discovery
        from .discovery import replay_item

        if calls and any(
            isinstance(p, Discovery) and p.execution == "client" for p in parts
        ):
            raise InferenceError("mixed_tool_search")
        replay = _ResponseReplay(
            scope,
            [
                replay_item(i)
                for i in response.output
                if i.type != "image_generation_call"
            ],
            text,
            batch,
        )
    return Completion(text, batch, finish, usage, replay, parts=tuple(parts))


def without_tool_choice(
    tools: list[dict[str, Any]], tool_choice: object
) -> list[dict[str, Any]]:
    """不能用 tool_choice 时的等价工具表：none → 不带工具；指定函数 → 只带它。"""

    if isinstance(tool_choice, dict):
        name = str((tool_choice.get("function") or {}).get("name") or "")
        return [
            tool
            for tool in tools
            if str((tool.get("function") or {}).get("name") or "") == name
        ]
    if tool_choice == "none":
        return []
    return tools


def tool_choice_unsupported(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    text = str(exc).lower()
    return (status in {400, 422} or status is None) and "tool_choice" in text


def multimodal_unsupported(error: BaseException) -> bool:
    text = str(error).lower()
    markers = (
        "multimodal",
        "vision",
        "image_url",
        "image input",
        "does not support image",
        "not support image",
        "images are not supported",
        "unsupported content type",
    )
    return any(marker in text for marker in markers)


def encode_question(q: Question) -> dict[str, Any]:
    if q.choices and q.levels:
        raise InferenceError("invalid_question")
    item: dict[str, Any] = {
        "type": "predicate",
        "name": q.name,
        "instructions": q.instructions,
    }
    if q.images:
        item["instructions"] = [
            {"type": "input_text", "text": q.instructions},
            *({"type": "input_image", "image_url": url} for url in q.images),
        ]
    if q.choices:
        item.update(type="choice", choices=[{"value": v} for v in q.choices])
    if q.levels:
        item.update(type="score", levels=[{"label": v} for v in q.levels])
    return item


def _parts(content: Any, role: str) -> None:
    from .decisions import _json_evidence

    if isinstance(content, str) and (content.strip() or role == "tool"):
        return
    if not isinstance(content, list) or not content:
        raise InferenceError("invalid_evidence")
    for part in content:
        if not isinstance(part, dict):
            raise InferenceError("invalid_evidence")
        kind = part.get("type")
        if "prompt_cache_breakpoint" in part and (
            role == "question"
            or kind not in {"input_text", "input_image"}
            or part["prompt_cache_breakpoint"] != {"mode": "explicit"}
        ):
            raise InferenceError("invalid_cache_boundary")
        if role == "assistant":
            if kind not in {"output_text", "refusal"} or not isinstance(
                part.get("text" if kind == "output_text" else "refusal"), str
            ):
                raise InferenceError("invalid_evidence")
        elif kind == "input_text" and isinstance(part.get("text"), str):
            continue
        elif role in {"user", "tool", "question"} and kind == "input_image":
            url = part.get("image_url")
            if (
                not isinstance(url, str)
                or not url.startswith(("data:image/", "https://", "http://"))
                or "file_id" in part
            ):
                raise InferenceError("invalid_evidence")
        elif kind == "input_json" and role in {"user", "question"}:
            _json_evidence(part.get("data"))
        else:
            raise InferenceError("invalid_evidence")


def validate_input(
    items: list[dict[str, Any]], questions: list[dict[str, Any]]
) -> None:
    if not items or not questions:
        raise InferenceError("invalid_decision_request")
    for question in questions:
        kind = question.get("type")
        if kind not in ("predicate", "choice", "score"):
            raise InferenceError("invalid_question")
        _parts(question.get("instructions"), "question")
        if kind != "predicate":
            options = question.get("choices" if kind == "choice" else "levels")
            if (
                not isinstance(options, list)
                or not 2 <= len(options) <= (255 if kind == "choice" else 10)
                or not all(isinstance(o, dict) for o in options)
            ):
                raise InferenceError("invalid_options")
    calls: dict[str, str] = {}
    for item in items:
        kind = item.get("type", "message")
        if kind == "message":
            role = item["role"]
            if role not in {"user", "system", "developer", "assistant"}:
                raise InferenceError("invalid_evidence")
            _parts(item["content"], role)
            continue
        key = item.get("call_id")
        if not isinstance(key, str) or not key:
            raise InferenceError("invalid_evidence")
        if kind in {"function_call", "custom_tool_call"} and key not in calls:
            if not item.get("name") or not isinstance(
                item.get("input" if kind == "custom_tool_call" else "arguments"), str
            ):
                raise InferenceError("invalid_evidence")
            calls[key] = kind + "_output"
        elif key in calls and calls[key] == kind:
            _parts(item.get("output"), "tool")
            calls[key] = ""
        else:
            raise InferenceError("invalid_evidence")


def decision_params(
    task: str,
    model: str,
    evidence: Evidence,
    source: tuple[Question, ...] | list[dict[str, Any]],
    *,
    limited: bool = False,
) -> tuple[dict[str, Any], tuple[Question, ...]]:
    from .decisions import Question, check_questions
    from .model import Request

    if isinstance(evidence, Request):
        from . import chat

        messages = tuple(chat.message(m) for m in evidence.messages)
    else:
        content = (
            evidence
            if isinstance(evidence, str)
            else [{"type": "input_json", "data": evidence}]
        )
        messages = ({"role": "user", "content": content},)
    questions = source if isinstance(source, list) else [q.encode() for q in source]
    items = []
    for message in messages:
        if limited and (
            set(message) != {"role", "content"} or message.get("role") != "user"
        ):
            raise InferenceError("unsupported_evidence")
        if message.get("type") in {
            "function_call",
            "custom_tool_call",
            "function_call_output",
            "custom_tool_call_output",
        }:
            items.append(message)
        else:
            rows = input_items([message])
            if message.get("phase") and rows and message.get("role") == "assistant":
                rows[0]["phase"] = message["phase"]
            items.extend(rows)
    validate_input(items, questions)
    params: dict[str, Any] = {"model": model, "questions": questions, "input": items}
    if limited:
        if any(
            m.get("role") != "user" or not isinstance(m.get("content"), (str, list))
            for m in items
        ) or any(not isinstance(q["instructions"], str) for q in questions):
            raise InferenceError("unsupported_evidence")
        if len(items) == 1 and isinstance(items[0]["content"], str):
            params["input"] = items[0]["content"]
        else:
            for m in items:
                parts = m["content"]
                if isinstance(parts, str):
                    m["content"] = [{"type": "input_text", "text": parts}]
                    continue
                for part in parts:
                    if "prompt_cache_breakpoint" in part or not (
                        part["type"] == "input_text"
                        or (
                            part["type"] == "input_image"
                            and model == "gpt-6-luna"
                            and part["image_url"].startswith("data:image/")
                        )
                    ):
                        raise InferenceError("unsupported_evidence")
        if any(
            len(json.dumps(params[k], ensure_ascii=False, separators=(",", ":")))
            > 512000
            for k in ("input", "questions")
        ):
            raise InferenceError("evidence_limit")
    else:
        params["prompt_cache_key"] = prefix_key(task, model, items, settings={})
    if isinstance(source, list):
        source = tuple(
            Question(
                q.get("name", ""),
                q["instructions"],
                tuple(c.get("value") for c in q["choices"])
                if q["type"] == "choice"
                else (),
                tuple(c.get("label") for c in q["levels"])
                if q["type"] == "score"
                else (),
            )
            for q in source
        )
        check_questions(source)
    return params, source


async def send_decision(
    client: Any, params: dict[str, Any]
) -> tuple[Any, dict[str, Any]]:
    raw = await client.decisions.create(**params)
    rows = getattr(raw, "answers", None)
    answers = {}
    if isinstance(rows, list):
        questions = params["questions"]
        if len(rows) == len(questions) and all(
            getattr(row, "name", None) is None for row in rows
        ):
            return raw, {q["name"]: row for q, row in zip(questions, rows, strict=True)}
        for row in rows:
            name = getattr(row, "name", None)
            if not isinstance(name, str) or name in answers:
                return raw, {}
            answers[name] = row
    return raw, answers


def decision_answer(q: Question, raw: Any) -> Answer:
    from .decisions import Answer, Probability, checked

    kind = getattr(raw, "type", None)
    probs = getattr(raw, "probabilities", None)
    if not isinstance(kind, str) or (
        probs is not None and (not isinstance(probs, list) or not probs)
    ):
        return Answer(q.name, "invalid")
    if any(
        not hasattr(p, "value") or not hasattr(p, "probability") for p in probs or ()
    ):
        return Answer(q.name, "invalid")
    value = getattr(raw, "probability" if kind == "predicate" else kind, None)
    return checked(
        q,
        kind,
        value,
        getattr(raw, "confidence", None),
        tuple(
            Probability(
                p.value,
                p.probability,
                getattr(p, "label", ""),
            )
            for p in probs or ()
        ),
    )


async def probe(client: Any, api: str, model: str, timeout: float) -> bool:
    """Exercise the configured protocol with a minimal, non-persistent request."""
    if api == "decisions":
        from .model import Request
        from .transport import Endpoint

        values = await Endpoint(client, model, timeout).decide(
            Request(({"role": "user", "content": "OK"},)),
            [{"type": "predicate", "name": "ok", "instructions": "Is the input OK?"}],
            route="probe",
        )
        return values is not None
    from .capabilities import model_capabilities

    native = (
        model_capabilities(str(getattr(client, "base_url", "")), model).protocol
        == "deepseek"
    )
    if api == "responses":
        response = await asyncio.wait_for(
            client.responses.create(
                model=model,
                input="Reply with OK.",
                max_output_tokens=128,
                **({"reasoning": {"effort": "none"}} if native else {"store": False}),
            ),
            timeout,
        )
        return (
            not response.error
            and response.status in {None, "completed"}
            and bool(response.output_text.strip())
        )
    if api != "chat":
        raise ValueError("Unknown protocol")
    chat = await asyncio.wait_for(
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with OK."}],
            stream=False,
            max_tokens=8,
            **({"extra_body": {"thinking": {"type": "disabled"}}} if native else {}),
        ),
        timeout,
    )
    return bool(chat.choices and (chat.choices[0].message.content or "").strip())
