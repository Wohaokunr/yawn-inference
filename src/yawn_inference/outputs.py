"""Project SDK and native extension fields into the same ordered result."""

from __future__ import annotations

from typing import Any

from .content import Artifact, Citation, HostedCall, Part, Source, Text, safe_url
from .errors import InferenceError
from .usage import _usage_value as get


def _rows(value: object) -> list[Any] | tuple[Any, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise InferenceError("invalid_hosted_result")
    return value


def _dimension(value: object) -> int | None:
    return value if type(value) is int and value > 0 else None


def _url(obj: Any, name: str = "url") -> str:
    value = get(obj, name)
    return str(value) if safe_url(value) else ""


def _source(obj: Any) -> Source:
    return Source(
        _url(obj), str(get(obj, "title") or ""), str(get(obj, "snippet") or "")
    )


def text_parts(text: str, annotations: Any) -> list[Part]:
    if not annotations:
        return [Text(text)]
    citations = []
    files = []
    for annotation in annotations:
        kind = get(annotation, "type")
        item = get(annotation, "url_citation") or annotation
        start, end = get(item, "start_index"), get(item, "end_index")
        if kind == "url_citation":
            source = _source(item)
            if not source.url:
                raise InferenceError("invalid_citation")
        elif kind in {"file_citation", "container_file_citation", "file_path"}:
            source = Source(
                title=str(get(item, "filename") or ""),
                file_id=str(get(item, "file_id") or ""),
                container_id=str(get(item, "container_id") or ""),
            )
            if not source.file_id:
                raise InferenceError("invalid_citation")
            if kind == "container_file_citation":
                files.append(
                    Artifact("file", "container", id=source.file_id, source=source)
                )
            else:
                start = end = get(item, "index")
        else:
            continue
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start <= end <= len(text)
        ):
            raise InferenceError("invalid_citation")
        citations.append(Citation(source, start, end))
    return [Text(text, tuple(citations)), *files]


def hosted_parts(
    item: Any, seen: set[str], usage: dict[str, int], *, native: bool
) -> list[Part]:
    """Count a completed server event once. Never dispatch it as a local call."""
    ident = get(item, "id")
    if not isinstance(ident, str) or not ident:
        raise InferenceError("invalid_hosted_call")
    if ident in seen:
        return []
    seen.add(ident)
    status = str(get(item, "status") or "unknown")
    kind = get(item, "kind")
    name = str(get(item, "type")).removesuffix("_call")
    action = get(item, "action")
    operation = str(get(action, "type") or "")
    container = str(get(item, "container_id") or "")
    sources: list[Source] = []
    artifacts: list[Artifact] = []
    counter = ""
    if name == "image_generation":
        from .images import _image

        counter = "images"
        operation = str(action or "auto")
        if status == "completed":
            artifacts.append(
                _image(
                    get(item, "result"),
                    edited=action == "edit",
                    ident=ident,
                    call_id=ident,
                    format=str(get(item, "output_format") or ""),
                    size=str(get(item, "size") or ""),
                )
            )
        elif status != "failed":
            raise InferenceError("incomplete_image")
    elif name == "file_search":
        counter = "file_searches"
        for result in _rows(get(item, "results")):
            file_id = get(result, "file_id")
            if not isinstance(file_id, str) or not file_id:
                raise InferenceError("invalid_search_scope")
            sources.append(
                Source(
                    file_id=file_id,
                    title=str(get(result, "filename") or ""),
                    snippet=str(get(result, "text") or ""),
                )
            )
    elif name == "code_interpreter":
        counter = "code_runs"
        for output in _rows(get(item, "outputs")):
            if get(output, "type") == "image" and status == "completed":
                artifacts.append(
                    Artifact("image", "container", call_id=ident, url=_url(output))
                )
    elif name in {"web_search", "deepseek_web_search", "deepseek_read_url"}:
        if kind:
            name = "deepseek_read_url" if kind == "read_link" else "deepseek_web_search"
        if not native:
            counter = (
                "searches"
                if operation == "search"
                else "fetches"
                if operation in {"open_page", "find_in_page"}
                else ""
            )
        for row in _rows(get(action, "sources") or get(item, "sources")):
            source = _source(row)
            if source.url:
                sources.append(source)
            if url := _url(row, "image_url"):
                artifacts.append(
                    Artifact(
                        "image",
                        "search",
                        source=source,
                        call_id=ident,
                        original_url=url,
                        url=url,
                    )
                )
        page = get(item, "page") or action
        if _url(page):
            sources.append(_source(page))
        for row in _rows(get(item, "results")):
            if get(row, "type") == "image_result":
                url = _url(row, "image_url")
                source = Source(_url(row, "source_website_url"))
                artifacts.append(
                    Artifact(
                        "image",
                        "search",
                        source=source,
                        call_id=ident,
                        url=url,
                        original_url=url,
                        thumbnail=_url(row, "thumbnail_url"),
                        caption=str(get(row, "caption") or ""),
                        width=_dimension(get(row, "image_width")),
                        height=_dimension(get(row, "image_height")),
                    )
                )
            else:
                source = _source(row)
            if source.url:
                sources.append(source)
    if counter and status == "completed":
        usage[counter] = usage.get(counter, 0) + 1
    return [
        HostedCall(
            ident,
            name,
            status,
            tuple(dict.fromkeys(sources)),
            operation,
            str(get(get(item, "error"), "code") or ""),
            container,
        ),
        *(artifacts if status == "completed" else ()),
    ]


def chat_parts(text: str, message: Any) -> tuple[Part, ...]:
    steps = get(message, "server_tool_calls")
    annotations = get(message, "annotations")
    if not steps and not annotations:
        return ()
    seen: set[str] = set()
    parts: list[Part] = []
    for step in _rows(steps):
        for item in _rows(get(step, "calls")):
            parts.extend(hosted_parts(item, seen, {}, native=True))
    if text:
        parts.extend(text_parts(text, annotations))
    return tuple(parts)
