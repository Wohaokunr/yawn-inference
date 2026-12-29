"""Endpoint-scoped protocol features. A model name alone never selects a vendor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

_FLASH = {"deepseek-flash", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"}
_LEGACY_TEXT = re.compile(
    r"^(?:.*/)?(?:deepseek-(?:chat|reasoner|coder)|mimo-v2(?:\.5)?-(?:pro|flash))(?:[-_:.].*)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    # Unknown capabilities leave the caller's policy and wire format intact.
    image_input: bool | None = None
    file_input: bool | None = None
    protocol: Literal["compatible", "deepseek"] = "compatible"
    thinking_top_p: bool = False
    json_object: bool | None = None
    max_output_tokens: int | None = None
    context_window: int | None = None


def supports_file_api(base_url: str) -> bool:
    url = urlsplit(base_url)
    return (
        url.scheme == "https"
        and url.netloc.lower() in {"api.deepseek.com", "api.deepseek.com:443"}
        and url.path.rstrip("/") in {"", "/v1", "/beta"}
        and not url.query
        and not url.fragment
    )


def model_capabilities(base_url: str, model: str) -> ModelCapabilities:
    if supports_file_api(base_url) and (model in _FLASH or model == "deepseek-v4-pro"):
        flash = model in _FLASH
        return ModelCapabilities(
            image_input=flash,
            file_input=flash,
            protocol="deepseek",
            thinking_top_p=flash,
            json_object=True,
            max_output_tokens=393216,
            context_window=1048576,
        )
    if _LEGACY_TEXT.match(model.strip()):
        return ModelCapabilities(image_input=False)
    return ModelCapabilities()
