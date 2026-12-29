"""统一读取两种协议的用量，供成本、调试与指标使用。"""

from __future__ import annotations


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
    if isinstance(deepseek_hit, int) or isinstance(deepseek_miss, int):
        return (
            int(deepseek_hit) if isinstance(deepseek_hit, int) else None,
            int(deepseek_miss) if isinstance(deepseek_miss, int) else None,
        )
    details = _usage_value(usage, "prompt_tokens_details", "input_tokens_details")
    cached = _usage_value(details, "cached_tokens") if details else None
    hit = int(cached) if isinstance(cached, int) else None
    miss = (
        max(int(prompt_tokens) - hit, 0)
        if isinstance(prompt_tokens, int) and hit is not None
        else None
    )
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
