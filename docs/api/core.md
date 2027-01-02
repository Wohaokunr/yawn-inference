# 请求与连接

[公开 API](README.md) · [协议和生命周期](../architecture/lifecycle.md)

## complete

字符串展开为一条用户消息。使用完毕自动释放此次创建的连接。模型提议的工具由调用方决定是否执行。

```text
async complete(route: Route, request: str | Request) -> Completion
```

## Route

优先用 `provider.route(model)` 绑定不可变配置。旧式 `Route(model, base_url, key)` 仍需同时提供地址和凭据。绑定后这两个属性及 `proxy` 只引用原 Provider 的值。更换凭据时先替换 Provider 再选择模型。默认只允许文字。内置模型省略 `api` 时使用 Chat，也可显式选择 Responses。独立协议省略 `api`，最终为 `None`。增加模态要同时满足端点支持和应用授权。

```text
Route(
    model: str,
    base_url: str = '',
    key: str = '',
    api: Literal['chat', 'responses'] | None = None,
    proxy: str | None = None,
    modalities: frozenset[str] = frozenset({'text'}),
    tools: bool = True,
    *,
    provider: Provider | None = None,
    limits: ModelCapabilities | None = None
)
```

## Turn

`content` 可以是一段文字或按顺序排列的部分。工具结果在 `call_id` 中填入原调用 ID。助手续接使用 `Completion.turn()`，不要解析或持久化 `continuation`。`parts` 统一为有序元组，`text` 提取文字。

```text
Turn(
    role: Literal['system', 'developer', 'user', 'assistant', 'tool'],
    content: str | tuple[Text | Media | Invocation, ...],
    call_id: str = '',
    continuation: object = None
)
```

## Media

按模态提供原始字节、该协议接受的字符串或绑定端点的 FileRef。内置图片字节应同时声明 `format`，如 `png`。单独的音频、视频和文件接口保留各自的限制。声明一种模态不会自动安装解码器或读取本地路径。

```text
Media(kind: Literal['image', 'audio', 'file', 'video'], source: str | bytes | FileRef, format: str = '', sample_rate: int | None = None)
```

## Tool

`parameters` 描述参数对象的 JSON Schema。传给 `tool_choice` 时按名字从本次许可中选择。`VoiceTool` 保留为相同类型的旧名称。

```text
Tool(name: str, description: str, parameters: dict[str, object])
```

## Prompt

由库传给直接绑定的生成函数。仅包含协议需要的业务字段与可选的借用连接。`max_tokens` 已扣除输入预留，仍须由实现写入上游请求。`turns` 为有序输入。`tools` 中没有远端托管动作。`http` 的创建与关闭归 Client 管理。

```text
Prompt(
    model: str,
    turns: tuple[Turn, ...],
    tools: tuple[Tool, ...],
    tool_choice: str | Tool | None,
    max_tokens: int | None,
    temperature: float | None,
    output_schema: dict[str, Any] | None,
    strict_output: bool,
    http: httpx.AsyncClient | None
)
```

## Request

一次交换所需的上下文、函数和限制。`tools` 是本地可执行函数的许可集合，托管动作放 `hosted`。`strict_output=True` 要求原生约束，不能用提示词代替。`owner` 是资源作用域，`current` 在发送和交付前重新核验。可能产生副作用时设置 `retryable=False`。`messages` 和 `tools` 接受语义对象，旧字典仅在协议边界转换。

```text
Request(
    messages: tuple[Turn | dict[str, Any], ...],
    tools: tuple[Tool | dict[str, Any], ...] = (),
    max_tokens: int | None = None,
    modalities: frozenset[str] = frozenset({'text'}),
    *,
    hosted: tuple[HostedTool, ...] = (),
    tool_search: Literal['client', 'server'] | None = None,
    owner: str = '',
    retryable: bool = True,
    token_budget: int | None = None,
    input_reserve: int = 0,
    tool_choice: str | Tool | dict[str, Any] | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    response_format: dict[str, Any] | None = None,
    output_schema: dict[str, Any] | None = None,
    strict_output: bool = False,
    thinking: Literal['enabled', 'disabled'] | None = None,
    extra_body: dict[str, Any] | None = None,
    current: Callable[[], Awaitable[bool]] | None = None,
    on_attempt: Callable[[], None] | None = None
)
Request.allows_call(name: str) -> bool
async Request.check_access(endpoint: Callable[[], Awaitable[bool]] | None = None) -> None
```

## Provider

专用服务的配置，无需设置聊天模型。传入非空的稳定 `owner` 操作文件、知识库、视频或远端任务。`current` 应实时检查授权和剩余额度。密钥不应出现在日志中。

```text
Provider(
    name: str,
    key: str = '',
    *,
    complete: Callable[[Prompt], Awaitable[Completion]] | None = None,
    stream: Callable[[Prompt], AsyncGenerator[Delta, None]] | None = None,
    auth_header: str | None = None,
    base_url: str = '',
    ocr: Literal['deepseek', 'mistral'] | OCRReader | None = None,
    search: Literal['deepseek', 'perplexity'] | WebSearch | None = None,
    fetch: Literal['deepseek'] | None = None,
    decisions: Literal['openai', 'openrouter'] | Decider | None = None,
    max_questions: int | None = None,
    generation: ModelCapabilities | None = None,
    owner: str = '',
    proxy: str | None = None,
    current: Callable[[], Awaitable[bool]] | None = None
)
Provider.route(
    model: str,
    *,
    api: Literal['chat', 'responses'] | None = None,
    modalities: frozenset[str] = frozenset({'text'}),
    tools: bool = True,
    limits: ModelCapabilities | None = None
) -> Route
Provider.require_owner(owner: str) -> None
```

`complete` 和 `stream` 独立可选，传入任意一个即确定生成协议。`name` 是由应用维护的稳定协议标识。独立协议无需 `key` 或 `base_url`。使用受管 HTTP 时，`auth_header` 指定密钥所在的原始请求头，省略时有密钥才使用 Bearer。详见[接入约定](../guide/protocols.md)。

以下三个函数均借用 `httpx.AsyncClient`，不能把连接存进业务记录或自行关闭。传入异步函数本身即可，无需导入类型别名。详见[操作选择和独立扩展](../guide/providers.md)。

| 参数 | 异步函数接收的实参 | 返回 |
| --- | --- | --- |
| `ocr` 的 OCRReader | `http, name: str, data: bytes` | `Sequence[OCRPage]` |
| `search` 的 WebSearch | `http, query: str, limit: int` | `SearchResult` |
| `decisions` 的 Decider | `http, model: str, evidence: Evidence, questions: tuple[Question, ...]` | `Decision` |

`provider.platform` 只标识内置 OpenAI 或 DeepSeek 资源接口，其他服务返回 `None`。`provider.decisions` 表示使用哪个判断协议。`provider.question_limit` 仅表示服务级的单批上限，`None` 也可能表示协议未声明上限。用 `route.capabilities.decisions is True` 判断选定模型是否具备已声明的判断能力。`identity` 绑定端点和凭据，`owner` 单独校验。`route.recovery_key` 和 `Client.route_identity()` 是同一模型的恢复标识，不含明文凭据。

## Client

推荐用 `async with Client(route) as client`。文本、Request、流和判断共用默认模型。同一服务的其他模型可用 `route=other_route` 选择。专用函数如 `search(client, query)` 只借用服务。只传 Provider 时，模型操作需显式指定 Route，缺失报 `no_route`。命名路由表按名字选择，只有唯一的 `default` 绑定同时提供服务。`usage` 是已报告用量的累计值，不能用并发差值推算一次请求。

`client.provider` 返回单一绑定的服务。`check_access` 由恢复中的宿主调用，仅复核当前授权，不创建连接或占用模型次数。每次真正发送时仍会重新校验。

```text
Client(
    routes: Route | Provider | Mapping[str, Route],
    *,
    transport: Transport | None = None,
    timeout: float = 45.0,
    retries: int = 0
)
async Client.close() -> None
async Client.check_access(request: Request, *, route: str | Route = 'default') -> None
async Client.complete(request: str | Request, *, route: str | Route = 'default') -> Completion
async Client.decide(
    evidence: Evidence,
    *,
    questions: Sequence[Question],
    route: str | Route = 'default'
) -> Decision
Client.route_identity(route: str | Route = 'default') -> str
Client.stream(request: str | Request, *, route: str | Route = 'default') -> AsyncGenerator[Delta, None]
```

## model_capabilities

根据服务地址、模型 ID 和协议做本地判断，不发探测请求。使用 Responses 时显式指定 `responses=True`。

```text
model_capabilities(base_url: str, model: str, *, responses: bool = False) -> ModelCapabilities
```

## ModelCapabilities

布尔能力的 `None` 表示未知。`hosted` 是已识别的服务端工具名集合。`functions` 区分可用、禁用和仅关闭推理后可用。`output_format` 是内置 SDK 的兼容转换。`protocol` 是内置编解码提示，独立绑定的有效值为 `None`。服务配置声明能力，`Route.limits` 仅能收紧，`Request` 在这个范围内选择本次需求。独立生成默认只允许文本，工具和输入模态需显式声明。

```text
ModelCapabilities(
    image_input: bool | None = None,
    file_input: bool | None = None,
    protocol: str | None = 'compatible',
    thinking_top_p: bool = False,
    json_object: bool | None = None,
    max_output_tokens: int | None = None,
    context_window: int | None = None,
    json_schema: bool | None = None,
    decisions: bool | None = None,
    audio_input: bool | None = None,
    video_input: bool | None = None,
    hosted: frozenset[str] | None = None,
    tool_search: Literal['client', 'both', 'none'] | None = None,
    functions: Literal['enabled', 'disabled', 'non_reasoning'] | None = None,
    reasoning_none: bool | None = None,
    background_windows: frozenset[str] | None = None
)
ModelCapabilities.output_format(schema: dict[str, Any], *, strict: bool) -> dict[str, Any] | None
```

## collect_stream

依次等待文本回调，核对完整终止状态并关闭流。回调中的内容可能仍是预览。

```text
async collect_stream(
    stream: AsyncGenerator[Delta, None],
    *,
    on_text: Callable[[str], Awaitable[None]] | None = None
) -> Completion
```

## StreamCollector

自行处理增量时按接收顺序调用 `feed`，读完流后 `result` 才能交付。由调用方负责关闭原流。

```text
StreamCollector()
StreamCollector.feed(delta: Delta) -> None
StreamCollector.result() -> Completion
```

## RequestQueue

同一个容量域共享一个队列。`slot` 在上下文内提供剩余秒数，排队也计时。`snapshot` 查看容量及等待。

```text
RequestQueue(limit: int, background: int)
RequestQueue.slot(timeout: float, *, priority: str = 'interactive') -> AsyncContextManager[float]
RequestQueue.snapshot() -> dict[str, Any]
```

## InferenceError

对外使用可分类的 `kind` 和 `usage`。不要用私有请求内容拼错误消息。

```text
InferenceError(kind: str, *, usage: dict[str, int] | None = None)
```

## ProviderUnavailableError

原有宿主区分提供方不可用的异常。保留现有捕获路径。

## classify_llm_error

将 SDK 或协议错误映射为可判断的类别。取消应继续传播。

```text
classify_llm_error(exc: BaseException) -> str
```
