"""Named independent questions about one shared body of evidence."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from .capabilities import ModelCapabilities, endpoint_name, openai_question_limit
from .errors import InferenceError
from .model import Request
from .usage import record_usage

if TYPE_CHECKING:
    from .provider import Provider

Evidence = str | Request | dict[str, object] | list[dict[str, object]]
Value = float | bool | str


@dataclass(frozen=True, slots=True)
class Question:
    name: str
    instructions: str = field(repr=False)
    choices: tuple[str | bool, ...] = ()
    levels: tuple[str, ...] = ()
    images: tuple[str, ...] = field(default=(), repr=False, kw_only=True)

    def encode(self) -> dict[str, Any]:
        """Return the legacy OpenAI wire representation."""
        from .openai import encode_question

        return encode_question(self)


@dataclass(frozen=True, slots=True)
class Probability:
    value: str | bool | int
    probability: float
    label: str = ""


@dataclass(frozen=True, slots=True)
class Answer:
    name: str
    type: Literal["predicate", "choice", "score", "refusal", "invalid"]
    value: Value | None = None
    confidence: float | None = None
    probabilities: tuple[Probability, ...] = ()

    def select(self, *, margin: float, confidence: float = 0) -> str | bool | None:
        """Abstain without a distribution, a clear winner and the requested certainty."""
        if not _in_range(margin, 1) or not _in_range(confidence, 1):
            raise ValueError("Invalid decision threshold")
        if (
            self.type != "choice"
            or self.confidence is None
            or self.confidence < confidence
            or len(self.probabilities) < 2
        ):
            return None
        winner = max(self.probabilities, key=lambda p: p.probability)
        second = max(p.probability for p in self.probabilities if p is not winner)
        if (
            winner.value != self.value
            or winner.probability <= second
            or winner.probability - second < margin
        ):
            return None
        return self.value if isinstance(self.value, (str, bool)) else None


@dataclass(frozen=True, slots=True)
class Decision:
    answers: tuple[Answer, ...]
    usage: dict[str, int]
    attempts: int = 1

    def __getitem__(self, name: str) -> Answer:
        for answer in self.answers:
            if answer.name == name:
                return answer
        raise KeyError(name)

    def values(self) -> dict[str, Value] | None:
        values = {a.name: a.value for a in self.answers if a.value is not None}
        return values if len(values) == len(self.answers) else None


def check_questions(questions: tuple[Question, ...]) -> None:
    if not questions:
        raise InferenceError("invalid_decision_request")
    names: set[str] = set()
    for q in questions:
        if (
            not isinstance(q.name, str)
            or not q.name.strip()
            or q.name in names
            or q.choices
            and q.levels
        ):
            raise InferenceError("invalid_question")
        names.add(q.name)
        options = q.choices or q.levels
        if options and (
            len(options) < 2
            or any(
                not (
                    (q.choices and type(v) is bool) or isinstance(v, str) and v.strip()
                )
                for v in options
            )
            or len(set(options)) != len(options)
        ):
            raise InferenceError("invalid_options")


def check_batch(
    request: Request,
    questions: tuple[Question, ...] | list[dict[str, Any]],
    caps: ModelCapabilities,
    provider: Provider | None,
    url: str,
) -> bool:
    """Validate common semantics and return whether the restricted wire format applies."""
    endpoint = endpoint_name(url) if provider is None else None
    # A legacy unbound SDK explicitly selects the OpenAI wire protocol.
    if caps.decisions is False or caps.decisions is None and (provider or endpoint):
        raise InferenceError("unsupported_decisions")
    if (
        request.tools
        or request.hosted
        or request.tool_choice
        or request.max_tokens is not None
        or request.extra_body
        or request.response_format
        or request.output_schema is not None
        or request.strict_output
        or request.tool_search is not None
        or request.thinking
        or request.temperature is not None
        or request.reasoning_effort
    ):
        raise InferenceError("unsupported_decision_options")
    limited = provider._limited_decisions if provider else endpoint == "routellm"
    limit = provider.question_limit if provider else openai_question_limit(limited)
    if limit and len(questions) > limit:
        raise InferenceError(f"question_limit_{limit}")
    if isinstance(questions, tuple):
        check_questions(questions)
        if any(
            not isinstance(q.instructions, str) or not q.instructions.strip()
            for q in questions
        ):
            raise InferenceError("invalid_question")
    return limited


def _json_evidence(data: object) -> None:
    if not (
        isinstance(data, dict)
        or isinstance(data, list)
        and all(isinstance(d, dict) for d in data)
    ):
        raise InferenceError("invalid_evidence")
    count = 0

    def visit(value: object, depth: int) -> None:
        nonlocal count
        count += 1
        if count > 10000 or (depth > 32 and isinstance(value, (list, dict))):
            raise InferenceError("evidence_limit")
        if isinstance(value, dict):
            for k, v in value.items():
                if not isinstance(k, str):
                    raise InferenceError("invalid_evidence")
                visit(v, depth + 1)
        elif isinstance(value, list):
            for v in value:
                visit(v, depth + 1)
        elif value is not None and type(value) not in (str, int, bool, float):
            raise InferenceError("invalid_evidence")

    visit(data, 1)
    try:
        if (
            len(
                json.dumps(
                    data, separators=(",", ":"), ensure_ascii=False, allow_nan=False
                ).encode()
            )
            > 262144
        ):
            raise InferenceError("evidence_limit")
    except ValueError:
        raise InferenceError("invalid_evidence") from None


def _in_range(value: object, upper: int) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= value <= upper
    )


def checked(
    q: Question,
    kind: str,
    value: Any,
    confidence: Any = None,
    distribution: tuple[Probability, ...] = (),
) -> Answer:
    """One validation policy for native values, never an inferred distribution."""
    invalid = Answer(q.name, "invalid")
    if kind == "refusal":
        return Answer(q.name, "refusal")
    if confidence is not None and not _in_range(confidence, 1):
        return invalid
    if kind == "predicate" and not (q.choices or q.levels or distribution):
        return Answer(q.name, "predicate", value) if _in_range(value, 1) else invalid
    if kind == "choice" and q.choices:
        if type(value) not in (str, bool) or value not in q.choices:
            return invalid
    elif kind == "score" and q.levels:
        if not _in_range(value, len(q.levels) - 1):
            return invalid
    else:
        return invalid
    if distribution:
        expected = set(q.choices or range(len(q.levels)))
        for p in distribution:
            if (
                not isinstance(p, Probability)
                or type(p.value) not in ((str, bool) if q.choices else (int,))
                or p.value not in expected
                or not _in_range(p.probability, 1)
                or q.levels
                and (type(p.value) is not int or q.levels[p.value] != p.label)
            ):
                return invalid
            expected.remove(p.value)
        if expected or not math.isclose(
            sum(p.probability for p in distribution), 1, abs_tol=1e-5
        ):
            return invalid
    return Answer(q.name, kind, value, confidence, distribution)


def parse_decision(
    answers: dict[str, Any],
    questions: tuple[Question, ...],
    usage: dict[str, int],
    decode: Callable[[Question, Any], Answer],
) -> Decision:
    if answers.keys() != {q.name for q in questions}:
        raise InferenceError("invalid_decision", usage=usage)
    return Decision(tuple(decode(q, answers[q.name]) for q in questions), usage)


def checked_decision(questions: tuple[Question, ...], result: Decision) -> Decision:
    """Normalize external answers in the caller's order and validate their native values."""
    if not isinstance(result, Decision):
        raise InferenceError("invalid_decision")
    usage = record_usage({}, result.usage)
    if (
        not isinstance(result.answers, tuple)
        or len(result.answers) != len(questions)
        or any(
            not isinstance(a, Answer) or not isinstance(a.name, str)
            for a in result.answers
        )
    ):
        raise InferenceError("invalid_decision", usage=usage)
    return parse_decision(
        {a.name: a for a in result.answers},
        questions,
        usage,
        lambda q, a: checked(q, a.type, a.value, a.confidence, a.probabilities),
    )
