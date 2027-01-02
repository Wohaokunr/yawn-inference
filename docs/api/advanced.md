# 宿主适配与计量

[公开 API](README.md) · [协议和生命周期](../architecture/lifecycle.md)

## Endpoint

借用宿主 SDK。每个实例同时仅允许一个交换。`observation` 仅代表最近一次，可能含私有输入。旧 `decide` 保留整批保守读取。

```text
Endpoint(
    client: Any,
    model: str,
    timeout: float,
    responses: bool = False,
    current: Callable[[], Awaitable[bool]] | None = None,
    without_choice: bool = False,
    base_url: str = '',
    provider: str = '',
    *,
    disable_retries: bool = False,
    pool: ClientPool | None = None
)
Endpoint.observation() -> tuple[dict[str, Any], Any]
async Endpoint.decide(
    request: Request,
    questions: list[dict[str, Any]],
    *,
    route: str = 'decision'
) -> dict[str, float | bool | str] | None
Endpoint.stream(request: Request, *, route: str = 'completion') -> AsyncGenerator[Delta, None]
async Endpoint.complete(request: Request, *, route: str = 'completion') -> Completion
```

## Transport

保留原有的单次字典传输。连接由提供方管理。多路由时只接管明确的默认旧路由，缺少默认路由会报错。新协议直接用 [Provider 的生成函数](../guide/protocols.md)。Client 负责授权、计量、超时和重试，旧实现仍需遵守传入的剩余时间与额度。

```text
async Transport.complete(route: Route, request: Request, timeout: float) -> Completion
```

## ClientPool

长期服务按路由属性复用 SDK 连接。停止时等待在途任务收尾后调用 `close`。

```text
ClientPool()
ClientPool.get(
    provider: str,
    base_url: str,
    api_key: str,
    *,
    proxy: str | None,
    retry: bool
) -> AsyncOpenAI
async ClientPool.close() -> None
```

## new_client

单独创建 SDK 客户端。调用者负责关闭并选择唯一的重试层。

```text
new_client(base_url: str, api_key: str, *, proxy: str | None, retry: bool) -> AsyncOpenAI
```

## request_params

将 Request 编码为目标协议的参数。直接调用时传入真实能力集。此函数不代替发送前授权。

```text
request_params(
    model: str,
    request: Request,
    *,
    responses: bool,
    stream: bool,
    task: str = 'completion',
    capabilities: ModelCapabilities | None = None,
    scope: str = ''
) -> dict[str, Any]
```

## request_completion

按协议发出单次 SDK 调用并返回底层结果，适合已有原生请求流程的宿主。

```text
async request_completion(
    client: Any,
    params: dict[str, Any],
    *,
    responses: bool,
    timeout: float
) -> Any
```

## response_deltas

解析原始 SDK 流并控制闲置等待。调用方须处理提前退出和流关闭。

```text
response_deltas(
    stream: Any,
    *,
    responses: bool,
    idle_timeout: float,
    scope: str = '',
    replay: bool = False
) -> AsyncGenerator[Delta, None]
```

## message_result

将 Chat 消息转换为统一完成结果，保留结束原因及用量。

```text
message_result(
    message: object,
    finish: str | None = None,
    usage: dict[str, int] | None = None
) -> Completion
```

## assistant_payload

重建模型消息。只有在相同身份、协议、模型和调用链内才允许沿用私有续接。

```text
assistant_payload(
    text: str,
    calls: Iterable[tuple[str, str, str]],
    *,
    continuation: object = None,
    include_reasoning: bool = False
) -> dict[str, Any]
```

## usage_tokens

提取提供商报告的用量，未报告的字段不推算成零。

```text
usage_tokens(response: object | None) -> dict[str, int]
```

## combine_usage

仅合并独立尝试。初始值传 `None`，缺失的一次传空映射。不要把同一请求中的累积快照多次求和。

```text
combine_usage(prior: dict[str, int] | None, current: dict[str, int]) -> dict[str, int]
```
