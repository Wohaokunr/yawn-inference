"""Map transport failures to non-sensitive error categories."""

from __future__ import annotations

import asyncio


class InferenceError(Exception):
    """A classified failure with known counters for this request only."""

    def __init__(self, kind: str, *, usage: dict[str, int] | None = None) -> None:
        self.kind = kind
        self.usage = dict(usage or {})
        super().__init__(kind)


_CONTEXT_LENGTH_MARKERS = (
    "context length",
    "context_length",
    "maximum context",
    "context window",
    "too many tokens",
    "reduce the length",
    "string too long",
)


def classify_llm_error(exc: BaseException) -> str:
    """把服务商异常归成一类：决定值不值得原样再试一次，也给诊断页一个说得清的原因。

    只看异常类型、HTTP 状态码和服务商自己的报错文字，不碰用户消息。
    """

    if isinstance(exc, InferenceError):
        return exc.kind
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    if isinstance(exc, ConnectionError):
        return "connection"
    from .clients import transport_error

    if kind := transport_error(exc):
        return kind
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    if status == 410:
        return "expired"
    text = str(exc).lower()
    if status == 429:
        # 余额/额度用完也常是 429，但等一下再试没有用。
        if "insufficient" in text or "quota" in text or "balance" in text:
            return "quota"
        return "rate_limited"
    if status in {401, 403}:
        return "auth"
    if status == 402:
        return "quota"
    if status in {400, 413, 422}:
        if status == 413 or any(marker in text for marker in _CONTEXT_LENGTH_MARKERS):
            return "context_length"
        return "bad_request"
    if status == 404:
        return "bad_request"
    if status in {408, 409}:
        return "server"
    if isinstance(status, int) and status >= 500:
        return "server"
    return "unknown"
