# 有序结果与决策

[公开 API](README.md) · [协议和生命周期](../architecture/lifecycle.md)

## Completion

`parts` 保留顺序和关联，`calls` 仅含本地函数。`turn()` 产生带不透明续接的助手输入，拒答或未完成的结果不能回填。`outcome` 区分完成、拒答、截断及其他异常。`searched` 需要成功证据。`lookup` 指向待回答的发现请求，`supply_tools` 接收当前许可的函数名并返回带回填的新结果。

```text
Completion(
    text: str = '',
    calls: tuple[Invocation, ...] = (),
    finish: str = 'stop',
    usage: dict[str, int] = {},
    continuation: object = None,
    *,
    parts: tuple[Part, ...] = ()
)
Completion.turn() -> Turn
Completion.supply_tools(names: tuple[str, ...]) -> Completion
```

## Delta

一次增量可能只有文本、调用片段、预览、完成状态或用量。`preview` 不能持久化为最终图。`usage` 默认为快照，`incremental=True` 表示新增量。调用标识、参数片段和终态约束见[流式约定](../guide/protocols.md#流式工具和状态)。

```text
Delta(
    text: str = '',
    index: int | None = None,
    call_id: str = '',
    name: str = '',
    arguments: str = '',
    finish: str | None = None,
    usage: dict[str, int] = {},
    continuation: object = None,
    *,
    preview: Artifact | None = None,
    incremental: bool = False,
    parts: tuple[Part, ...] = ()
)
```

## Part

可直接使用 `isinstance` 识别的联合类型，成员为 Text、Artifact、HostedCall、Invocation、Discovery 和 VideoEvidence。

## Text

一段原文和属于这段原文的注解。拼接前按原文定位。

```text
Text(text: str, citations: tuple[Citation, ...] = ())
```

## Citation

片段内的左闭右开范围。只有来源而无精确范围时不要捏造行内位置。

```text
Citation(source: Source, start: int | None = None, end: int | None = None)
```

## Source

一个网页或文件出处。容器文件通过 `container_id` 与 `file_id` 关联。

```text
Source(
    url: str = '',
    title: str = '',
    snippet: str = '',
    file_id: str = '',
    container_id: str = ''
)
```

## Artifact

`origin` 区分检索、生成、编辑、预览、容器和合成。`display_url` 考虑过期状态，可能为空。`data` 存直接产物，Opus 按 `packets` 保留分包。二进制与会话记录分开管理。

```text
Artifact(
    kind: Literal['image', 'audio', 'file'],
    origin: Literal['generated', 'edited', 'search', 'container', 'speech', 'preview'],
    data: bytes = b'',
    format: str = '',
    id: str = '',
    call_id: str = '',
    source: Source | None = None,
    url: str = '',
    thumbnail: str = '',
    original_url: str = '',
    caption: str = '',
    width: int | None = None,
    height: int | None = None,
    expires_at: int | None = None,
    sample_rate: int | None = None,
    channels: int | None = None,
    packets: tuple[bytes, ...] = (),
    usage: dict[str, int] = {}
)
```

## HostedCall

服务端动作及其状态，只观察和计量。`sources` 为相关出处。

```text
HostedCall(
    id: str,
    name: str,
    status: str,
    sources: tuple[Source, ...] = (),
    action: str = '',
    error: str = '',
    container_id: str = ''
)
```

## Invocation

客户端待处理函数调用。先核对 ID、授权和参数，再执行并按 ID 回填。

```text
Invocation(id: str, name: str, arguments: str)
```

## Discovery

`loaded=None` 表示尚未回填。空元组表示本次没有匹配项。服务端发现不需要客户端再执行一次。

```text
Discovery(
    execution: Literal['server', 'client'],
    call_id: str = '',
    query: str = '',
    loaded: tuple[str, ...] | None = None
)
```

## decide

用一组证据提交多道独立问题。Evidence 可以是字符串、JSON 对象、结构化输入列表或仅含证据的 Request。服务需明确支持对应的数据形态。`decide` 和 `Client.decide` 都保留整批用量。OpenAI 数组按唯一题名对齐，只有全部缺名且数量刚好一致时才按位置对齐。OpenRouter 和[外部判断函数](../guide/providers.md#只接一个操作)按名对齐。缺题、重名、部分缺名或多余答案均拒绝整批。缺值、无效分布和逐题拒答不会产生可执行选择。

```text
async decide(route: Route, evidence: Evidence, *, questions: Sequence[Question]) -> Decision
```

## Question

默认做真假判断，`choices` 指定候选，`levels` 描述评分等级，二者互斥。OpenAI 原生协议支持题目图片。OpenRouter 请使用用户输入中的图片，无法等价表达的证据在发送前拒绝。`Question.encode` 仅用于旧的 OpenAI 数组接口。

```text
Question(
    name: str,
    instructions: str,
    choices: tuple[str | bool, ...] = (),
    levels: tuple[str, ...] = (),
    *,
    images: tuple[str, ...] = ()
)
Question.encode() -> dict[str, Any]
```

## Decision

通过 `result["问题名"]` 逐题读取，包括拒答和无效答案。`values()` 仅在整批有效时返回映射。`usage` 是批次口径。

```text
Decision(answers: tuple[Answer, ...], usage: dict[str, int], attempts: int = 1)
Decision.values() -> dict[str, Value] | None
```

## Answer

Value 是布尔、字符串或数值。用 `select` 为 choice 题设置前两名最小差距和置信度下限。无法判定返回 `None`。

```text
Answer(
    name: str,
    type: Literal['predicate', 'choice', 'score', 'refusal', 'invalid'],
    value: Value | None = None,
    confidence: float | None = None,
    probabilities: tuple[Probability, ...] = ()
)
Answer.select(*, margin: float, confidence: float = 0) -> str | bool | None
```

## Probability

保留候选或评分档位的原始概率，不从生成的文字自行推断。

```text
Probability(value: str | bool | int, probability: float, label: str = '')
```
