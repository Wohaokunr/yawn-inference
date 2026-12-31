"""统一读取两种协议的用量，供成本、调试与指标使用。"""

from __future__ import annotations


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
