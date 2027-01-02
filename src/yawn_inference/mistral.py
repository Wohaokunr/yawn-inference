"""Mistral OCR with direct inline input, no public URL or staging service."""

from __future__ import annotations

from base64 import b64encode
from pathlib import Path

from .client import Client
from .clients import post_json
from .errors import InferenceError
from .files import Document, OCRPage, _read

_MIME = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


async def recognize(
    client: Client,
    file: Path | bytes,
    name: str,
    model: str | None,
    pages: tuple[int, ...] | None,
) -> Document:
    if not isinstance(model, str) or not model.strip():
        raise InferenceError("missing_ocr_model")
    if pages is not None and (
        not pages
        or any(type(p) is not int or p < 0 for p in pages)
        or len(set(pages)) != len(pages)
    ):
        raise InferenceError("invalid_pages")
    name, data = await _read(file, name, 50_000_000)
    mime = _MIME.get(Path(name).suffix.lower())
    if not mime:
        raise InferenceError("unsupported_file")
    key = "image_url" if mime.startswith("image") else "document_url"
    if key == "image_url" and pages not in (None, (0,)):
        raise InferenceError("invalid_pages")
    document = {
        "type": key,
        key: f"data:{mime};base64,{b64encode(data).decode('ascii')}",
    }
    body = {
        "model": model,
        "document": document,
        **({"pages": list(pages)} if pages else {}),
    }
    raw = await client._do(
        lambda: post_json(client._http(), "/ocr", body, 100 * 1024**2)
    )
    rows = raw.get("pages")
    info = raw.get("usage_info", {})
    if not isinstance(rows, list) or not isinstance(info, dict):
        raise InferenceError("invalid_ocr")
    processed = info.get("pages_processed")
    if processed is not None and (type(processed) is not int or processed != len(rows)):
        raise InferenceError("invalid_ocr")
    result = []
    for row in rows:
        if not isinstance(row, dict) or "index" not in row or "markdown" not in row:
            raise InferenceError("invalid_ocr")
        scores = row.get("confidence_scores")
        if scores is not None and not isinstance(scores, dict):
            raise InferenceError("invalid_ocr")
        result.append(
            OCRPage(
                row["index"],
                row["markdown"],
                format="markdown",
                confidence=(scores or {}).get("average_page_confidence_score"),
            )
        )
    if pages and {p.index for p in result} != set(pages):
        raise InferenceError("invalid_ocr")
    return Document(
        None,
        tuple(result),
        None,
        {"ocr_pages": processed} if processed is not None else {},
    )
