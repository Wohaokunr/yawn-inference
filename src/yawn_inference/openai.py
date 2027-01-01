"""OpenAI 协议边界。应用只保留一种回合格式，Responses 无状态续接。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .errors import InferenceError
from .model import ChatReplay, Completion, Invocation, assistant_payload

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openai.types.responses import Response


@dataclass(frozen=True, slots=True, repr=False)
class _ResponseReplay:
    scope: str
    output: list[dict[str, Any]]
    text: str
    calls: tuple[Invocation, ...]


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
            else:
                msg = dict(msg)
        result.append(msg)
    return result


def _part(part: dict[str, Any]) -> dict[str, Any]:
    kind = part["type"]
    if kind == "text":
        return {"type": "input_text", "text": part["text"]}
    if kind == "image_url":
        image = part["image_url"]
        return {
            "type": "input_image",
            "image_url": image["url"],
            "detail": image.get("detail", "auto"),
        }
    if kind == "file":
        return {**part.get("file", part), "type": "input_file"}
    if kind == "input_audio":
        raise InferenceError("unsupported_modality")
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
                    "output": content or "",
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
        key: settings[key]
        for key in ("tools", "text", "reasoning", "questions")
        if key in settings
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
        args["tools"] = [
            {"type": "function", "strict": False, **tool["function"]} for tool in tools
        ]
        if not native:
            args["include"] = ["reasoning.encrypted_content"]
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
    refused = False
    partial = response.status == "incomplete" or response.incomplete_details is not None
    for item in response.output:
        if getattr(item, "status", None) in {"in_progress", "incomplete"}:
            partial = True
        if item.type == "function_call" and not partial:
            calls.append(Invocation(item.call_id, item.name, item.arguments))
        elif item.type == "message":
            for part in item.content:
                if part.type == "output_text":
                    texts.append(part.text)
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
    if calls or replay_text:
        replay = _ResponseReplay(
            scope,
            [i.model_dump(mode="json", exclude_none=True) for i in response.output],
            text,
            batch,
        )
    return Completion(text, batch, finish, usage, replay)


def _in_range(value: object, upper: int) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= value <= upper
    )


def decision_values(
    answers: list[Any], questions: list[dict[str, Any]]
) -> dict[str, float | bool | str] | None:
    """按名称核对整批答案。拒答、缺项、越界或重复都不视为肯定判断。"""

    expected = {q["name"]: q for q in questions}
    values: dict[str, float | bool | str] = {}
    for answer in answers:
        question = expected.pop(answer.name, None)
        if not question or answer.type != question["type"]:
            return None
        if answer.type == "predicate" and _in_range(answer.probability, 1):
            values[answer.name] = answer.probability
        elif (
            answer.type == "choice"
            and isinstance(answer.choice, (str, bool))
            and answer.choice in [option["value"] for option in question["choices"]]
        ):
            values[answer.name] = answer.choice
        elif answer.type == "score" and _in_range(
            answer.score, len(question["levels"]) - 1
        ):
            values[answer.name] = answer.score
        else:
            return None
    return values if not expected and len(values) == len(questions) else None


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


def decision_params(
    task: str, model: str, messages: Sequence[Any], questions: list[dict[str, Any]]
) -> dict[str, Any]:
    params = {"model": model, "questions": questions, "input": input_items(messages)}
    params["prompt_cache_key"] = prefix_key(task, model, messages, settings=params)
    return params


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
