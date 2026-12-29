"""Retry policy for bounded non-streaming calls returning classified outcomes."""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections.abc import Awaitable, Callable
from email.utils import parsedate_to_datetime
from typing import TypeVar

T = TypeVar("T")

TRANSIENT_ERRORS = frozenset({"timeout", "rate_limited", "server", "connection"})
RETRYABLE_ERROR_KINDS = TRANSIENT_ERRORS | {"empty", "unknown"}

# 没有 error_kind 的旧结果（测试替身、其他实现）按 outcome 判断。
_LEGACY_RETRY_OUTCOMES = frozenset({"timeout", "empty", "error"})
# 再试之前停多久（秒）。限流要多等一会儿，别立刻撞第二次。
RETRY_PAUSE_SECONDS: dict[str, float] = {
    "rate_limited": 3.0,
    "server": 1.5,
    "connection": 1.5,
}
DEFAULT_RETRY_PAUSE_SECONDS = 1.0
# 再试至少要留这么多时间给模型，否则试了也只是再超时一次。
MIN_RETRY_WINDOW_SECONDS = 15.0
_MAX_RETRY_DELAY = 120.0


def error_kind(result: object) -> str:
    """失败原因；拿不到细分原因时退回 outcome。"""

    return str(
        getattr(result, "error_kind", "") or getattr(result, "outcome", "") or ""
    )


def should_retry(result: object) -> bool:
    if getattr(result, "message", None) is not None:
        return False
    retryable = getattr(result, "retryable", None)
    if isinstance(retryable, bool) and getattr(result, "error_kind", ""):
        return retryable
    return str(getattr(result, "outcome", "")) in _LEGACY_RETRY_OUTCOMES


def retry_after_seconds(exc: BaseException) -> float | None:
    """Read the public HTTP headers, including rate limits longer than our budget."""
    headers = getattr(getattr(exc, "response", None), "headers", {})
    for name, scale in (("retry-after-ms", 1000), ("retry-after", 1)):
        raw = headers.get(name)
        if not raw:
            continue
        try:
            delay = float(raw) / scale
        except ValueError:
            if scale != 1:
                continue
            try:
                delay = parsedate_to_datetime(raw).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                continue
        if math.isfinite(delay) and delay >= 0:
            return delay
    return None


def retry_pause(result: object) -> float:
    return RETRY_PAUSE_SECONDS.get(error_kind(result), DEFAULT_RETRY_PAUSE_SECONDS)


async def complete_with_retry(
    call: Callable[[], Awaitable[T]],
    *,
    retries: int = 1,
    deadline: float | None = None,
    pause: float | None = None,
    on_retry: Callable[[T, int], None] | None = None,
) -> T:
    """请求一次模型；没拿到回复且值得再试时，停一下原样再请求。

    ``call`` 每次调用都发起同一个请求。``deadline`` 是 ``time.monotonic()`` 口径的回合
    期限，停顿之后剩余时间不足 ``MIN_RETRY_WINDOW_SECONDS`` 就直接返回第一次的结果。
    ``on_retry(result, attempt)`` 在每次再试之前调用（记日志、记 Trace），抛错不影响重试。
    """

    result = await call()
    for attempt in range(max(retries, 0)):
        if not should_retry(result):
            break
        wait = retry_pause(result) if pause is None else max(pause, 0.0)
        hint = getattr(result, "retry_after", None)
        if hint is not None:
            # Never shorten a server delay to fit a turn or park a worker indefinitely.
            if hint > _MAX_RETRY_DELAY:
                break
            wait = max(wait, hint)
        if (
            deadline is not None
            and time.monotonic() + wait + MIN_RETRY_WINDOW_SECONDS > deadline
        ):
            break
        if on_retry is not None:
            with contextlib.suppress(Exception):
                on_retry(result, attempt + 1)
        if wait > 0:
            await asyncio.sleep(wait)
        if deadline is not None and time.monotonic() >= deadline:
            break
        result = await call()
    return result


__all__ = [
    "DEFAULT_RETRY_PAUSE_SECONDS",
    "MIN_RETRY_WINDOW_SECONDS",
    "RETRYABLE_ERROR_KINDS",
    "RETRY_PAUSE_SECONDS",
    "complete_with_retry",
    "error_kind",
    "retry_after_seconds",
    "retry_pause",
    "should_retry",
]
