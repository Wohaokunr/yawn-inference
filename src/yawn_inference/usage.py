"""Normalize token counters and meter each exchange exactly once."""

from __future__ import annotations

from collections import Counter

from .errors import InferenceError


def check_usage(usage: dict[str, int]) -> None:
    """Check counters reported by a direct implementation, never infer them."""
    if not isinstance(usage, dict) or any(
        not isinstance(key, str)
        or not key
        or key == "attempts"
        or type(value) is not int
        or value < 0
        for key, value in usage.items()
    ):
        raise InferenceError("invalid_usage")


def record_usage(
    snapshot: dict[str, int],
    counts: dict[str, int],
    *,
    incremental: bool = False,
    account: Counter[str] | None = None,
) -> dict[str, int]:
    """Settle one attempt. Repeated snapshots never bill twice or erase a charge."""
    check_usage(counts)
    if (
        "input_tokens" in counts
        or "output_tokens" in counts
        or "prompt_cache_hit_tokens" in counts
        or "prompt_cache_miss_tokens" in counts
    ):
        # Legacy aliases. Derive a total only after merging split updates.
        aliases = usage_tokens({"usage": counts})
        aliases.pop("total_tokens", None)
        counts = {**counts, **aliases}
    if "total_tokens" in counts:
        if not incremental and counts["total_tokens"] < snapshot.get("total_tokens", 0):
            raise InferenceError("invalid_usage", usage=snapshot)
        if "reported_tokens" in snapshot:
            previous = snapshot.pop("reported_tokens")
            if account is not None:
                account["reported_tokens"] -= previous
    for key, value in counts.items():
        before = snapshot.get(key, 0)
        change = value if incremental else value - before
        snapshot[key] = before + change
        if account is not None:
            account[key] += change
    if (
        "total_tokens" not in counts
        and "reported_tokens" not in snapshot
        and ("prompt_tokens" in counts or "completion_tokens" in counts)
        and "prompt_tokens" in snapshot
        and "completion_tokens" in snapshot
    ):
        total = snapshot["prompt_tokens"] + snapshot["completion_tokens"]
        change = total - snapshot.get("total_tokens", 0)
        if change >= 0:
            if account is not None:
                account["total_tokens"] += change
            snapshot["total_tokens"] = total
    return snapshot


def combine_usage(
    prior: dict[str, int] | None, current: dict[str, int]
) -> dict[str, int]:
    """Sum exact counters and retain a lower bound if any attempt lacks a total."""
    if prior is None:
        return current.copy()
    exact = {
        key: count + current[key] for key, count in prior.items() if key in current
    }
    if "total_tokens" not in exact:
        reported = sum(
            part.get("total_tokens", part.get("reported_tokens", 0))
            for part in (prior, current)
        )
        if reported:
            exact["reported_tokens"] = reported
    return exact


def _usage_value(value: object, name: str, alternate: str = "") -> object:
    item = value.get(name) if isinstance(value, dict) else getattr(value, name, None)
    if item is None and alternate:
        return _usage_value(value, alternate)
    return item


def _prompt_cache_usage(usage: object | None) -> tuple[int | None, int | None]:
    """Return provider-reported prompt cache hit/miss token counts.

    DeepSeek exposes ``prompt_cache_hit_tokens`` / ``prompt_cache_miss_tokens``
    directly on ``usage``. OpenAI-compatible endpoints commonly expose only
    ``prompt_tokens_details.cached_tokens``; in that case the miss count can be
    derived from total prompt tokens without changing billing semantics.
    """

    if usage is None:
        return None, None
    prompt_tokens = _usage_value(usage, "prompt_tokens", "input_tokens")
    deepseek_hit = _usage_value(usage, "prompt_cache_hit_tokens")
    deepseek_miss = _usage_value(usage, "prompt_cache_miss_tokens")
    details = _usage_value(usage, "prompt_tokens_details", "input_tokens_details")
    cached = (
        deepseek_hit
        if deepseek_hit is not None
        else _usage_value(details, "cached_tokens")
    )
    hit = cached if type(cached) is int and cached >= 0 else None
    miss = deepseek_miss if type(deepseek_miss) is int and deepseek_miss >= 0 else None
    if type(prompt_tokens) is int:
        if miss is None and hit is not None and prompt_tokens >= hit:
            miss = prompt_tokens - hit
        elif hit is None and miss is not None and prompt_tokens >= miss:
            hit = prompt_tokens - miss
    return hit, miss


def usage_tokens(response: object | None) -> dict[str, int]:
    """同一份用量用于指标、回合预算和调试。未报告与报告为零分开。"""
    usage = _usage_value(response, "usage")
    if usage is None:
        return {}
    hit, miss = _prompt_cache_usage(usage)
    inputs = _usage_value(usage, "prompt_tokens_details", "input_tokens_details")
    outputs = _usage_value(usage, "completion_tokens_details", "output_tokens_details")
    values = {
        "prompt_tokens": _usage_value(usage, "prompt_tokens", "input_tokens"),
        "completion_tokens": _usage_value(usage, "completion_tokens", "output_tokens"),
        "total_tokens": _usage_value(usage, "total_tokens"),
        "cached_tokens": hit,
        "cache_miss_tokens": miss,
        "cache_write_tokens": _usage_value(inputs, "cache_write_tokens"),
        "reasoning_tokens": _usage_value(outputs, "reasoning_tokens"),
        "safety_tokens": _usage_value(outputs, "safety_tokens"),
    }
    tools = _usage_value(usage, "server_tool_use")
    if tools is not None:
        for name, unit in (
            ("tool_search", "searches"),
            ("tool_fetch", "fetches"),
            ("tool_image_search", "image_searches"),
        ):
            values[unit] = _usage_value(tools, name)
    counts = {
        key: value for key, value in values.items() if type(value) is int and value >= 0
    }
    if (
        values["total_tokens"] is None
        and "prompt_tokens" in counts
        and "completion_tokens" in counts
    ):
        counts["total_tokens"] = counts["prompt_tokens"] + counts["completion_tokens"]
    return counts
