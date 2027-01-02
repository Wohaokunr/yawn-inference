"""OpenRouter Decisions uses named questions and a single, role-free state."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from .decisions import Answer, Evidence, Probability, Question, _json_evidence, checked
from .errors import InferenceError
from .model import Request


def _state(evidence: Evidence) -> object:
    if isinstance(evidence, str):
        if not evidence.strip():
            raise InferenceError("invalid_evidence")
        return evidence
    if not isinstance(evidence, Request):
        _json_evidence(evidence)
        # A JSON array must never turn into remote media references.
        if isinstance(evidence, list) and any("type" in row for row in evidence):
            raise InferenceError("ambiguous_evidence")
        return evidence
    if len(evidence.messages) != 1:
        raise InferenceError("unsupported_evidence")
    from .chat import message

    msg = message(evidence.messages[0])
    if msg.get("role") != "user" or set(msg) != {"role", "content"}:
        raise InferenceError("unsupported_evidence")
    content = msg["content"]
    if isinstance(content, str):
        return _state(content)
    if not isinstance(content, list) or not content:
        raise InferenceError("invalid_evidence")
    parts: list[Any] = []
    for part in content:
        if not isinstance(part, dict):
            raise InferenceError("invalid_evidence")
        kind = part.get("type")
        if (
            kind in ("input_text", "text")
            and set(part) == {"type", "text"}
            and isinstance(part["text"], str)
        ):
            parts.append(part["text"])
        elif kind in ("image_url", "input_image") and set(part) == {
            "type",
            "image_url",
        }:
            image = part["image_url"]
            url = (
                image["url"]
                if isinstance(image, dict) and set(image) == {"url"}
                else image
            )
            if not isinstance(url, str) or not url.startswith(
                ("data:image/", "https://", "http://")
            ):
                raise InferenceError("invalid_evidence")
            parts.append({"type": "image_url", "image_url": {"url": url}})
        elif (
            kind == "input_json" and set(part) == {"type", "data"} and len(content) == 1
        ):
            _json_evidence(part["data"])
            return _state(part["data"])
        else:
            raise InferenceError("unsupported_evidence")
    return parts


def decision_params(
    model: str, evidence: Evidence, questions: tuple[Question, ...]
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for q in questions:
        if q.images:
            raise InferenceError("unsupported_question_image")
        item: dict[str, Any] = {"type": "noul", "instructions": q.instructions}
        opts = q.choices or q.levels
        if opts:
            if q.choices:
                # Opaque keys keep True, "true" and arbitrary user labels distinct.
                item.update(
                    type="choice",
                    criteria={
                        f"v{i}": json.dumps(v, ensure_ascii=False)
                        for i, v in enumerate(opts)
                    },
                )
            else:
                item.update(type="score", criteria=list(opts))
        rows[q.name] = item
    return {"model": model, "state": _state(evidence), "questions": rows}


async def send_decision(
    client: Any, params: dict[str, Any]
) -> tuple[SimpleNamespace, dict[str, Any]]:
    raw = await client.post("/decisions", body=params, cast_to=str)

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        row = dict(pairs)
        if len(row) != len(pairs):
            raise InferenceError("invalid_decision")
        return row

    try:
        body = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        raise InferenceError("invalid_decision") from None
    if not isinstance(body, dict):
        raise InferenceError("invalid_decision")
    answers = body.get("answers")
    if not isinstance(answers, dict):
        answers = {}
    return SimpleNamespace(answers=answers, usage=body.get("usage")), answers


def decision_answer(q: Question, row: Any) -> Answer:
    invalid = Answer(q.name, "invalid")
    if not isinstance(row, dict):
        return invalid
    kind = row.get("type")
    if kind == "refusal":
        return Answer(q.name, "refusal")
    if kind == "noul":
        return checked(q, "predicate", row.get("noul"))
    if kind not in ("choice", "score"):
        return invalid
    value = row.get(kind)
    mapping: dict[str, Any]
    if kind == "choice":
        mapping = {f"v{i}": v for i, v in enumerate(q.choices)}
        if not isinstance(value, str) or value not in mapping:
            return invalid
        value = mapping[value]
    else:
        mapping = {str(i): i for i in range(len(q.levels))}
        if "legend" in row and row["legend"] != {
            k: q.levels[i] for k, i in mapping.items()
        }:
            return invalid
    probs = row.get("probabilities")
    distribution = ()
    if probs is not None:
        if not isinstance(probs, dict) or probs.keys() != mapping.keys():
            return invalid
        distribution = tuple(
            Probability(v, probs[k], q.levels[v] if kind == "score" else "")
            for k, v in mapping.items()
        )
    return checked(q, kind, value, row.get("confidence"), distribution)
