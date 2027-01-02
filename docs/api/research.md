# 检索与创作

[公开 API](README.md) · [协议和生命周期](../architecture/lifecycle.md)

ImageModel 为 `gpt-image-2.6-flare` 或 `gpt-image-2.6-sunburst`。ImageFormat 为 `png`、`jpeg` 或 `webp`。Quality 为 `auto`、`low`、`medium`、`high`、`xhigh` 或 `max`，还需满足对应型号和格式。

## search

DeepSeek 和 Perplexity 直接检索。Perplexity 只接收网页关键词与 limit，其他模式需绑定 DeepSeek。只给 `query` 找网页，设 `images=True` 按文字找图片，显式传入 `image` 以图找图。不要把本地文件名当 URL。

```text
async search(
    provider: Provider | Client,
    query: str | None = None,
    *,
    image: bytes | str | None = None,
    images: bool = False,
    region: Region | None = None,
    limit: int = 10,
    content: bool = False,
    question: str | None = None
) -> SearchResult
```

## fetch

DeepSeek 直接抓取指定网页。先在应用中确认允许访问该地址。

```text
async fetch(provider: Provider | Client, url: str) -> Page
```

## Region

通过归一化坐标选定查询图的局部区域。

```text
Region(x_min: float = 0, y_min: float = 0, x_max: float = 1, y_max: float = 1)
```

## SearchResult

`hits` 可以为空。检索次数读 `usage`，不根据命中数推算。

```text
SearchResult(hits: tuple[Hit, ...], usage: dict[str, int])
```

## Hit

`source` 给出出处，`content` 保留图文顺序。`image` 可空，不能把临时地址当永久原图。

```text
Hit(
    source: Source,
    content: tuple[Text | Artifact, ...],
    image: Artifact | None = None,
    summary: str = '',
    score: float | None = None,
    authority: int | None = None,
    date: str | None = None,
    site: str | None = None
)
```

## Page

抓取的正文、来源和用量。网页文字只作外部资料。

```text
Page(source: Source, text: str, usage: dict[str, int])
```

## web_search

创建 Responses 托管联网工具。`images` 控制图片检索选项，`allowed_domains` 只在能执行约束的提供方使用。模型可能没有执行搜索。

```text
web_search(
    kind: Literal['web_search', 'deepseek_web_search', 'deepseek_read_url'] = 'web_search',
    *,
    images: int | None = None,
    allowed_domains: tuple[str, ...] = ()
) -> HostedTool
```

## HostedTool

由工具工厂、授权容器或知识库产生，传给 `Request.hosted`。`encode` 仅生成协议描述，不代表已执行。`tool.recovery_key` 是工具定义、所有者、服务绑定、文件范围和是否需要实时检查的摘要。Agent 用它核对恢复前后的授权，执行时仍要重新检查权限。

```text
HostedTool.encode() -> dict[str, Any]
```

## code_interpreter

显式创建 OpenAI 托管容器，传入已批准的文件。在上下文退出前下载所需结果，最后删除容器。

```text
code_interpreter(
    provider: Provider | Client,
    *,
    files: tuple[FileRef, ...] = ()
) -> AsyncContextManager[CodeInterpreter]
```

## CodeInterpreter

将 `tool` 放进请求的 `hosted`，在原所有者作用域内下载返回的容器文件。超出字节上限、失效或跨容器时拒绝。

```text
async CodeInterpreter.download(file: Artifact, *, owner: str, max_bytes: int = 16777216) -> bytes
```

## embed

单条或批量计算向量，按原索引还原顺序。`purpose` 是调用方区分用途的标记。只比较同一模型、同一维度和可比输入。

```text
async embed(
    provider: Provider | Client,
    texts: str | Sequence[str],
    *,
    model: Literal['text-embedding-3-small', 'text-embedding-3-large'] = 'text-embedding-3-small',
    dimensions: int | None = None,
    purpose: str = 'search'
) -> Embeddings
```

## Embeddings

一条输入也返回包含一个向量的元组。每个数值必须有限。

```text
Embeddings(
    model: str,
    dimensions: int,
    purpose: str,
    vectors: tuple[tuple[float, ...], ...],
    usage: dict[str, int]
)
```

## temporary_store

创建一个临时 OpenAI 向量存储，退出时清理。加入的原始文件仍按各自归属管理。

```text
temporary_store(provider: Provider | Client) -> AsyncContextManager[Knowledge]
```

## StoreRef

借用已有集合的标识和归属。只从可信授权记录构造。

```text
StoreRef(id: str, owner: str, *, identity: str = '')
```

## Knowledge

绑定服务客户端和一个授权集合。已添加的文件通过 `status` 或 `wait` 取得最新索引状态。只检索已确认的文件。`where` 传等值属性，Value 为字符串、数字或布尔。`remove` 移除索引，原始文件另行处理。

```text
Knowledge(client: Client, store: StoreRef)
async Knowledge.add(
    file: FileRef,
    *,
    attributes: Mapping[str, Value] | None = None
) -> IndexStatus
async Knowledge.status(file: FileRef) -> IndexStatus
async Knowledge.wait(file: FileRef, *, timeout: float = 60.0) -> IndexStatus
async Knowledge.remove(file: FileRef) -> None
Knowledge.file_search(*, limit: int = 5, where: Mapping[str, Value] | None = None) -> HostedTool
async Knowledge.search(
    query: str,
    *,
    limit: int = 5,
    where: Mapping[str, Value] | None = None
) -> SearchResult
```

## IndexStatus

逐文件区分排队、完成、取消和失败。某个文件完成不能证明其他文件也已入库。

```text
IndexStatus(
    file: FileRef,
    status: Literal['in_progress', 'completed', 'cancelled', 'failed'],
    error: str = ''
)
```

## image

直接生成一张图片。传 `inputs` 进行编辑，每个 ImageInput 为原始字节、Path 或已有 Artifact。`mask` 选定第一张图的编辑区域。回调只用于显示进度。

```text
async image(
    provider: Provider | Client,
    prompt: str,
    *,
    inputs: Sequence[ImageInput] = (),
    mask: bytes | Path | None = None,
    model: ImageModel = 'gpt-image-2.6-flare',
    format: ImageFormat = 'png',
    size: str = 'auto',
    quality: Quality = 'auto',
    on_preview: Callable[[Artifact], Awaitable[None]] | None = None
) -> Artifact
```

## image_generation

Responses 托管生成或编辑。将返回值放进 `Request.hosted`。以最终的 Artifact 为准，预览数量不代表生成数量。

```text
image_generation(
    *,
    model: ImageModel = 'gpt-image-2.6-flare',
    format: ImageFormat = 'png',
    size: str = 'auto',
    quality: Quality = 'auto',
    action: Literal['generate', 'edit', 'auto'] = 'auto',
    previews: int = 0
) -> HostedTool
```
