"""Public, ordered output. Citation offsets are local to their text part."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from .files import FileRef


def safe_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        url = urlsplit(value)
        return (
            url.scheme in {"http", "https"}
            and bool(url.hostname)
            and url.username is None
        )
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class Source:
    url: str = field(default="", repr=False)
    title: str = field(default="", repr=False)
    snippet: str = field(default="", repr=False)
    file_id: str = ""
    container_id: str = ""


@dataclass(frozen=True, slots=True)
class Citation:
    source: Source
    start: int | None = None
    end: int | None = None


@dataclass(frozen=True, slots=True)
class Text:
    text: str = field(repr=False)
    citations: tuple[Citation, ...] = ()


@dataclass(frozen=True, slots=True)
class Artifact:
    kind: Literal["image", "audio", "file"]
    origin: Literal["generated", "edited", "search", "container", "speech", "preview"]
    data: bytes = field(default=b"", repr=False)
    format: str = ""
    id: str = ""
    call_id: str = ""
    source: Source | None = None
    url: str = field(default="", repr=False)
    thumbnail: str = field(default="", repr=False)
    original_url: str = field(default="", repr=False)
    caption: str = field(default="", repr=False)
    width: int | None = None
    height: int | None = None
    expires_at: int | None = None

    sample_rate: int | None = None
    channels: int | None = None
    packets: tuple[bytes, ...] = field(default=(), repr=False)
    usage: dict[str, int] = field(default_factory=dict, compare=False)
    _edit: tuple[str, str] | None = field(default=None, repr=False, compare=False)

    @property
    def expired(self) -> bool:
        return self.expires_at is not None and time.time() >= self.expires_at

    @property
    def display_url(self) -> str:
        return "" if self.expired else self.url or self.thumbnail


@dataclass(frozen=True, slots=True)
class HostedCall:
    id: str
    name: str
    status: str
    sources: tuple[Source, ...] = ()
    action: str = ""
    error: str = ""
    container_id: str = ""


@dataclass(frozen=True, slots=True)
class Invocation:
    id: str
    name: str
    arguments: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class Tool:
    """A function offered by the application. Execution stays with the caller."""

    name: str
    description: str
    parameters: dict[str, object] = field(repr=False)


@dataclass(frozen=True, slots=True)
class Media:
    """Inline content, a URL, or an explicitly scoped file reference."""

    kind: Literal["image", "audio", "file", "video"]
    source: str | bytes | FileRef = field(repr=False)
    format: str = ""
    sample_rate: int | None = None


@dataclass(frozen=True, slots=True)
class Turn:
    """Ordered input. A tool result refers to one previous invocation."""

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | tuple[Text | Media | Invocation, ...] = field(repr=False)
    call_id: str = ""
    continuation: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.role not in {"system", "developer", "user", "assistant", "tool"}:
            raise ValueError("Unknown turn role")
        if (self.role == "tool") != bool(self.call_id):
            raise ValueError("Only a tool result needs a call ID")
        if self.role != "assistant" and (
            self.continuation is not None
            or not isinstance(self.content, str)
            and any(isinstance(p, Invocation) for p in self.content)
        ):
            raise ValueError("Only an assistant can supply calls or continuation")

    @property
    def parts(self) -> tuple[Text | Media | Invocation, ...]:
        return (Text(self.content),) if isinstance(self.content, str) else self.content

    @property
    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return "".join(p.text for p in self.content if isinstance(p, Text))


@dataclass(frozen=True, slots=True)
class Discovery:
    execution: Literal["server", "client"]
    call_id: str = ""
    query: str = field(default="", repr=False)
    loaded: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class VideoRead:
    call_id: str
    video_id: str
    start: float
    end: float
    modalities: tuple[str, ...]
    fps: float | None = None
    size: tuple[int, int] | None = None
    crop: tuple[int, int, int, int] | None = None
    compression: float | None = None


@dataclass(frozen=True, slots=True)
class VideoEvidence:
    read: VideoRead
    timestamps: tuple[float, ...] = ()
    audio_start: float | None = None
    audio_end: float | None = None

    def near(self, second: float, *, tolerance: float) -> bool:
        """Only timestamps returned for actual frames can support a visual claim."""
        return any(abs(t - second) <= tolerance for t in self.timestamps)


Part = Text | Artifact | HostedCall | Invocation | Discovery | VideoEvidence
