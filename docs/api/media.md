# 文件、语音与视频

[公开 API](README.md) · [协议和生命周期](../architecture/lifecycle.md)

FilePurpose 按提供方选择。通用为 `user_data`，DeepSeek 识别用 `text_recognition` 或 `rich_layout_recognition`，OpenAI 还可用 `assistants` 和 `batch`。

## upload

显式上传并取得归调用方管理的文件。字节输入需要文件名。默认有效期一小时，是否接受 `None` 由对应协议决定。

```text
async upload(
    provider: Provider | Client,
    file: Path | bytes,
    *,
    name: str = '',
    purpose: FilePurpose = 'user_data',
    expires_after: int | None = 3600
) -> OwnedFile
```

## temporary_file

临时上传。退出时清理原文件，不要将短期 ID 写入永久会话。

```text
temporary_file(
    provider: Provider | Client,
    file: Path | bytes,
    *,
    name: str = '',
    purpose: FilePurpose = 'user_data'
) -> AsyncContextManager[FileRef]
```

## FileRef

借用的引用。`state` 标明活动、临时或已删。`check` 验证归属、格式和到期。用 `part` 构造输入，Request 同时声明 owner 和所需模态。

```text
FileRef(
    id: str,
    provider: Literal['openai', 'deepseek'],
    owner: str,
    name: str = '',
    purpose: str = '',
    expires_at: int | None = None,
    size: int | None = None,
    *,
    identity: str = ''
)
FileRef.check(provider: Provider) -> None
FileRef.part(
    kind: Literal['file', 'image', 'audio'] = 'file',
    *,
    sample_rate: int | None = None
) -> dict[str, Any]
```

## OwnedFile

由 `upload` 创建的可删除引用。只有文件所有者才能管理生命周期，不能把借来的 ID 直接当作自己的上传。

```text
OwnedFile(
    id: str,
    provider: Literal['openai', 'deepseek'],
    owner: str,
    name: str = '',
    purpose: str = '',
    expires_at: int | None = None,
    size: int | None = None,
    *,
    identity: str = ''
)
```

## file_info

刷新元数据，保留与原引用共享的本地状态。不会取得新的删除授权。

```text
async file_info(provider: Provider | Client, file: FileRef) -> FileRef
```

## delete_file

删除当前身份拥有的文件。纯借用引用无删除权限。

```text
async delete_file(provider: Provider | Client, file: FileRef) -> None
```

## ocr

直接识别图像或文档，不创建向量库。ParseMode 为 `text_recognition` 或 `rich_layout_recognition`。

```text
async ocr(
    provider: Provider | Client,
    file: Path | bytes,
    *,
    name: str = '',
    purpose: ParseMode = 'text_recognition',
    model: str | None = None,
    pages: tuple[int, ...] | None = None
) -> Document
```

## Document

保留页列表和实际用量。Mistral 需要 model，支持 PDF 原始页号 pages，输出 Markdown。详情见[按页读取](../guide/providers.md#按页读取)。逐页检查 `page.truncated`。

```text
Document(
    id: str | None,
    pages: tuple[OCRPage, ...],
    purpose: ParseMode | None,
    usage: dict[str, int]
)
```

## OCRPage

页索引从零开始，保留原文和完成状态，`length` 需要在引用时说明缺失。truncated 为 None 时完整性未知，只有明确 stop 才返回 False。

```text
OCRPage(
    index: int,
    text: str,
    finish_reason: Literal['length', 'stop'] | None = None,
    *,
    format: Literal['text', 'markdown'] = 'text',
    confidence: float | None = None
)
```

## transcribe

录音转写。字节需传真实文件名。支持的提供方可用 `on_text` 接收增量。

```text
async transcribe(
    provider: Provider | Client,
    file: Path | bytes,
    *,
    name: str = '',
    on_text: Callable[[str], Awaitable[None]] | None = None
) -> Transcript
```

## Transcript

最终文字、已报告语种及用量。不能把文字转写当作原始声音分析。

```text
Transcript(text: str, languages: tuple[str, ...], usage: dict[str, int])
```

## synthesize

合成已确认文本。AudioFormat 取 `pcm`、`wav` 或 `opus`，可选范围取决于提供方和输入方式。AudioSink 是接收字节的异步回调。分段文字输入采用 DeepSeek WebSocket。

```text
async synthesize(
    provider: Provider | Client,
    text: str | AsyncIterable[str],
    *,
    voice: str = '',
    format: AudioFormat = 'pcm',
    filter_markdown: bool = True,
    on_audio: AudioSink | None = None
) -> Artifact
```

## realtime

使用 OpenAI Realtime 打开独立的双工会话。需要安装 `realtime` 扩展，退出上下文关闭连接。

```text
realtime(
    provider: Provider | Client,
    *,
    instructions: str = '',
    tools: tuple[VoiceTool, ...] = ()
) -> AsyncContextManager[VoiceSession]
```

## VoiceTool

明确授予的函数描述。接收端仍要校验参数和权限，库不执行本地命令。

```text
VoiceTool(name: str, description: str, parameters: dict[str, object])
```

## VoiceSession

`append` 发送 24 kHz 单声道 PCM16，`commit` 结束一轮输入。单个接收者调用 `receive`。播放端通过 `played` 按项目报告累计已播毫秒。中断时先清本地缓冲，再 `interrupt`。工具按原调用 ID 回填。

```text
async VoiceSession.append(pcm: bytes) -> None
async VoiceSession.commit() -> None
VoiceSession.played(item_id: str, milliseconds: int) -> None
async VoiceSession.interrupt() -> None
async VoiceSession.tool_output(call_id: str, output: str) -> None
async VoiceSession.receive() -> VoiceEvent
```

## VoiceEvent

分辨开始、语音、文字、结束、打断与函数请求。收到的字节不代表已经播出。

```text
VoiceEvent(
    kind: Literal['started', 'audio', 'text', 'done', 'interrupted', 'tool'],
    response_id: str,
    item_id: str = '',
    audio: bytes = b'',
    text: str = '',
    status: str = '',
    call: Invocation | None = None,
    usage: dict[str, int] = {}
)
```

## analyze_video

由服务端读取上传文件，或显式传入 LocalVideo 响应模型请求。返回 Completion，证据见 `parts`。

```text
async analyze_video(
    provider: Provider | Client,
    video: FileRef | LocalVideo,
    question: str,
    *,
    max_rounds: int = 4,
    max_output_tokens: int = 2048
) -> Completion
```

## LocalVideo

提供真实的本地媒体信息和异步 `read` 回调。解码由应用完成。无法读取时返回 `None`，不能用封面代替。

```text
LocalVideo(
    id: str,
    owner: str,
    duration: float,
    width: int,
    height: int,
    fps: float,
    has_audio: bool,
    read: Callable[[VideoRead], Awaitable[Segment | None]]
)
```

## VideoRead

由协议生成的读取请求。时间和帧率是计划值，须根据 `call_id` 和视频 ID 回填。

```text
VideoRead(
    call_id: str,
    video_id: str,
    start: float,
    end: float,
    modalities: tuple[str, ...],
    fps: float | None = None,
    size: tuple[int, int] | None = None,
    crop: tuple[int, int, int, int] | None = None,
    compression: float | None = None
)
```

## Segment

这次实际取得的帧和可选音频，只有取得的内容可作为证据。

```text
Segment(frames: tuple[Frame, ...] = (), audio: Clip | None = None)
```

## Frame

`timestamp` 为实际帧所在秒数，`data` 为编码后的图像。

```text
Frame(timestamp: float, data: bytes)
```

## Clip

实际音轨片段。以秒记录起点与可用时长。

```text
Clip(
    start: float,
    data: bytes,
    format: Literal['wav', 'm4a'] = 'wav',
    duration: float | None = None
)
```

## VideoEvidence

`timestamps` 仅列真实取得的帧。`near` 在给定容差内检查时间点，音频和申请区间不能替代画面。

```text
VideoEvidence(
    read: VideoRead,
    timestamps: tuple[float, ...] = (),
    audio_start: float | None = None,
    audio_end: float | None = None
)
VideoEvidence.near(second: float, *, tolerance: float) -> bool
```
