"""Explicit image creation and editing. Returned bytes are never placed in history."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from .client import Client, Provider, service
from .content import Artifact
from .errors import InferenceError
from .files import _read
from .hosted import HostedTool
from .usage import usage_tokens

ImageModel = Literal["gpt-image-2.6-flare", "gpt-image-2.6-sunburst"]
ImageFormat = Literal["png", "jpeg", "webp"]
Quality = Literal["auto", "low", "medium", "high", "xhigh", "max"]
ImageInput = bytes | Path | Artifact


def _settings(
    model: ImageModel, format: ImageFormat, size: str, quality: Quality
) -> dict[str, Any]:
    if (
        model not in ("gpt-image-2.6-flare", "gpt-image-2.6-sunburst")
        or format not in ("png", "webp", "jpeg")
        or quality not in ("auto", "low", "medium", "high", "xhigh", "max")
    ):
        raise InferenceError("unsupported_image_options")
    if size != "auto":
        if not re.fullmatch(r"\d{2,4}x\d{2,4}", size):
            raise InferenceError("invalid_image_size")
        w, h = map(int, size.split("x"))
        if (
            w % 16
            or h % 16
            or max(w, h) > min(3840, 3 * min(w, h))
            or not 655360 <= w * h <= 8294400
        ):
            raise InferenceError("invalid_image_size")
    return {"model": model, "output_format": format, "size": size, "quality": quality}


def image_generation(
    *,
    model: ImageModel = "gpt-image-2.6-flare",
    format: ImageFormat = "png",
    size: str = "auto",
    quality: Quality = "auto",
    action: Literal["generate", "edit", "auto"] = "auto",
    previews: int = 0,
) -> HostedTool:
    """Offer a hosted image tool. The main model chooses whether to invoke it."""
    settings = _settings(model, format, size, quality)
    if (
        type(previews) != int
        or not 0 <= previews <= 3
        or action not in ("generate", "edit", "auto")
    ):
        raise InferenceError("unsupported_image_options")
    settings["action"] = action
    if previews:
        settings["partial_images"] = previews
    return HostedTool("image_generation", json.dumps(settings))


def _format(data: bytes) -> str:
    if (
        data.startswith(b"\x89PNG\r\n\x1a\n")
        and len(data) >= 33
        and data[12:16] == b"IHDR"
    ):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    raise InferenceError("invalid_image")


def _image(
    encoded: object,
    *,
    edited: bool = False,
    preview: bool = False,
    format: str = "",
    size: str = "",
    ident: str = "",
    call_id: str = "",
) -> Artifact:
    if not isinstance(encoded, str) or not encoded or len(encoded) > 100 * 1024**2:
        raise InferenceError("incomplete_image")
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError:
        raise InferenceError("invalid_image") from None
    actual = _format(data)
    if format and format != actual:
        raise InferenceError("invalid_image")
    width = height = None
    if actual == "png":
        width, height = (
            int.from_bytes(data[16:20], "big"),
            int.from_bytes(data[20:24], "big"),
        )
        if not data.endswith(b"IEND\xaeB\x60\x82") or not width or not height:
            raise InferenceError("incomplete_image")
    elif re.fullmatch(r"\d+x\d+", size):
        width, height = map(int, size.split("x"))
    if (
        actual == "jpeg"
        and not data.endswith(b"\xff\xd9")
        or actual == "webp"
        and int.from_bytes(data[4:8], "little") + 8 != len(data)
    ):
        raise InferenceError("incomplete_image")
    return Artifact(
        "image",
        "preview" if preview else "edited" if edited else "generated",
        data,
        actual,
        id=ident or "img_" + uuid4().hex,
        call_id=call_id,
        width=width,
        height=height,
    )


async def _input(source: ImageInput, n: int) -> tuple[str, bytes]:
    if isinstance(source, Artifact):
        if source.kind != "image" or source.origin not in ("generated", "edited"):
            raise InferenceError("expected_final_image")
        source = source.data
    _, data = await _read(source, "image", 50_000_000 - 1)
    return f"image-{n}.{_format(data)}", data


async def image(
    provider: Provider | Client,
    prompt: str,
    *,
    inputs: Sequence[ImageInput] = (),
    mask: bytes | Path | None = None,
    model: ImageModel = "gpt-image-2.6-flare",
    format: ImageFormat = "png",
    size: str = "auto",
    quality: Quality = "auto",
    on_preview: Callable[[Artifact], Awaitable[None]] | None = None,
) -> Artifact:
    """Create one image or edit the supplied images. A mask applies to the first."""
    params = _settings(model, format, size, quality)
    if (
        not prompt.strip()
        or isinstance(inputs, (bytes, str))
        or len(inputs) > 16
        or (mask is not None and not inputs)
    ):
        raise InferenceError("invalid_image_input")
    params.update(prompt=prompt, n=1)
    preview = on_preview is not None
    if preview:
        params.update(stream=True, partial_images=2)
    async with service(provider, timeout=180) as client:
        p = client.provider
        if p.platform != "openai":
            raise InferenceError("unsupported_image")
        await client._authorize_service()
        scope = sha256(repr((p.owner, p.identity, model)).encode()).hexdigest()
        if inputs:
            files = []
            for idx, source in enumerate(inputs):
                if isinstance(source, Artifact) and source._edit:
                    owner, state = source._edit
                    if owner != scope:
                        raise InferenceError("wrong_owner")
                    if idx == 0 and mask is None and not preview:
                        # Multipart is stateless. Older SDKs also support these wire fields.
                        params["extra_body"] = {"encrypted_edit_state": state}
                files.append(await _input(source, idx))
            params["image"] = files
            if mask is not None:
                _, raw = await _read(mask, "mask.png", 4_000_000 - 1)
                first = files[0][1]
                if (
                    _format(raw) != "png"
                    or _format(first) != "png"
                    or raw[16:24] != first[16:24]
                    or raw[25] not in (4, 6)
                ):
                    raise InferenceError("invalid_image_mask")
                params["mask"] = ("mask.png", raw)

        async def submit() -> Artifact:
            sdk = client._sdk().images
            raw: Any = (
                await sdk.edit(**params) if inputs else await sdk.generate(**params)
            )
            if on_preview is not None:
                async with raw:
                    async for event in raw:
                        kind = "image_edit" if inputs else "image_generation"
                        if event.type == kind + ".partial_image":
                            await on_preview(
                                _image(
                                    event.b64_json,
                                    preview=True,
                                    format=event.output_format,
                                    size=event.size,
                                )
                            )
                        elif event.type == kind + ".completed":
                            raw = event
                            break
                    else:
                        raise InferenceError("incomplete_image")
                row = raw
            else:
                if not raw.data or len(raw.data) != 1:
                    raise InferenceError("incomplete_image")
                row = raw.data[0]
            usage = {**usage_tokens(raw), "images": 1}
            result = _image(
                row.b64_json,
                edited=bool(inputs),
                format=raw.output_format or format,
                size=raw.size or size,
            )
            state = getattr(row, "encrypted_edit_state", None)
            return replace(result, usage=usage, _edit=(scope, state) if state else None)

        artifact = await client._do(submit)
        client.usage.update(artifact.usage)
        return artifact
