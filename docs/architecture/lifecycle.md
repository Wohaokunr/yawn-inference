# 请求、交付与资源生命周期

[手册](../README.md) · [路由 API](../api/core.md) · [宿主适配](../api/advanced.md)

`Route` 选择实现，`Client` 检查许可、期限和额度，并在交付前复核授权。

| 绑定 | 发送内容 | 资源归属 |
| --- | --- | --- |
| `Provider(complete=...)` 或 `Provider(stream=...)` | `Request → Prompt → 函数 → Completion / Delta`。只在输入是旧字典时读取兼容字段 | 无地址则不建连接。有地址时借用 Client 持有的 HTTP 客户端 |
| 内置模型 | `Request → Endpoint → 原生编码 → SDK → 事件或结果` | Client 首次发送时建 SDK，显式借入的 Endpoint 除外 |
| 老式 `transport=` | `Request → 兼容字典 → Transport.complete` | 传输由调用方持有 |

三条路径共用模型许可、尝试通知、重试预算、错误分类和交付保护。流按下游读取速度前进，结束前不交付可执行结果。[协议接入](../guide/protocols.md)列出实现需要负责的部分。专用服务按操作独立选择。

## 请求与连接

`Provider` 保存连接配置，`Route` 固定模型、协议、模态和限制，`Client` 持有活连接与累计用量。`Client(route)` 等同于只含该默认路由的表。`Client(service)` 也可以用 `route=service.route(...)` 选择模型。两种写法都只借用同一服务，地址、凭据、代理、所有者和动态检查不能在一次请求中被替换。多路由表不会隐式挑第一条提供搜索等服务。

同一绑定下，内置生成和内建判断复用 SDK 连接，外部生成、网页搜索、OCR 和外部判断函数可以复用直接 HTTP 连接。两类连接各自按需创建。默认不读取环境代理，不自动跟随重定向。`ClientPool` 统一持有两类连接，退出时并发关闭。借用的 SDK、回调收到的 HTTP 客户端都由原创建者关闭，不能放入快照。用户回调不得私建重试循环。由宿主明确决定是否重试。请求已结算而交付时撤权，仍保留已知用量，拒绝交付正文。流中已读到的用量即使在复核期间取消也会结算，取消后等待清理完成。

- `Route` 是不可变配置。内置模型默认使用 `"chat"`，可以显式选择 `"responses"`。独立协议不填 `api`。实例的文本表示隐藏密钥、代理和服务地址。不要导出、记录或序列化含凭据的整个配置。
- `await complete(route, request)` 适合单次调用。密集调用使用 `Client`，在服务启动时创建、停服时等待所有任务结束再关闭。每次 `Client.complete` 或 `Client.stream` 都使用独立的请求状态，连接池按提供方、服务地址、凭据、代理和重试选项隔离。
- 已有 SDK 连接时可借用 `Endpoint(sdk_client, model, timeout, responses=False)`。一个 Endpoint 同时只能处理一次交换，重叠调用会抛出 `InferenceError("endpoint_busy")`。`params`、`response`、`result`、`usage` 和 `first_text_seconds` 只代表最近一次交换，可能含私有信息。并发请求各建一个 Endpoint。原 SDK 连接由宿主关闭。

设置 `OPENAI_API_KEY` 后可独立运行。下例会将一条文字请求发送给 OpenAI，按模型用量计费。

```python
import asyncio
import os

from yawn_inference import Client, Provider, Request, collect_stream

route = Provider("openai", os.environ["OPENAI_API_KEY"]).route(
    "gpt-6-luna", api="responses"
)


async def display(text: str) -> None:
    print(text, end="", flush=True)


async def main():
    request = Request(
        ({"role": "user", "content": "用一句话概括春天。"},),
        max_tokens=512,
    )
    async with Client(route) as client:
        answer = await collect_stream(client.stream(request), on_text=display)
    print("\n", answer.finish, answer.usage)


asyncio.run(main())
```

`collect_stream` 按到达顺序等待回调，关闭提前结束的流，收齐函数参数并核对结束标记。`StreamCollector` 供需要逐个处理 `Delta` 的宿主使用。Chat 的结束标记之后仍可能有用量事件。Responses 的完成事件之后会继续读到 SDK 流结束，让 HTTP/1.1 连接可以复用。此时若又收到内容会报 `stream_after_finish`。这一等待仍受截止时间限制。Responses 的最终正文可补齐预览遗漏的后缀，和已发文字冲突时抛出 `stream_mismatch`。仅在成功收集完整结果后处理工具。中途失败的预览不能作为成功交付。

## 请求选项和协议

| 选项 | 实际行为 |
| --- | --- |
| `max_tokens` | 正整数，OpenAI Chat 使用 `max_completion_tokens`，其他 Chat 使用原字段，Responses 转成 `max_output_tokens`。未指定时，服务 `generation` 或路由 `limits` 明确设置的上限会随请求发送。不会自行抬高到供应商要求的最小值 |
| `tools`、`tool_choice` | 只接收本次声明且允许的函数名。指定函数必须位于工具表中。`none` 或无工具时拒绝意外调用。仍需由应用验证参数、权限和业务结果 |
| `response_format` | Responses 转为 `text.format`，支持 `json_schema` 的命名和约束。原生 DeepSeek Chat 只支持其约定的 JSON 格式 |
| `temperature`、`reasoning_effort` | Chat 发送相应参数。Responses 映射至 `reasoning.effort`，仅显式为 `none` 时附带温度，其余情况告警。请核实目标模型是否接受 |
| `thinking`、`extra_body` | 不支持的 Responses 思考开关会提示。保留其余提供方扩展。禁止覆盖模型、输入、工具、选择、流或存储控制。显式或预算导出的输出上限也不可用 `max_tokens`、`max_completion_tokens`、`max_output_tokens` 覆盖 |
| 图片、文件、音频 | 在 Route 的 `modalities` 显式授权。Request 会纳入已识别的消息模态。Responses 图片、文件映射到 `input_image` 与 `input_file`。原生 `input_audio` 在 Astra 6.3 的用户或工具输入上可用。文件 ID 按提供方、账号和应用归属管理 |
| continuation | `assistant_payload` 可携带原始私有续接。协议、凭据、模型或已公开文本和调用不匹配时，不能沿用私有回放。不要把续接、推理内容或请求体写入日志或检查点 |

在官方 DeepSeek HTTPS 根地址、`/v1` 或 `/beta` 上，`model_capabilities` 结合地址和模型 ID 识别 Flash、相应别名和 V4 Pro。强制 Chat 工具会关闭思考，部分采样值会被调整或忽略并发出诊断。`json_object` 需要在提示中说明 JSON，空对象文本或无效 JSON 不会作为已验证文字发布。专用操作通过[公开函数](../api/media.md)调用。库不自动探测、上传、切换模型或替换目标地址。

## 重试、撤权和计量

`Client(retries=0)` 默认不做库级重试。`retries=n` 表示第一次发送之后最多再试 n 次可重试错误。SDK 自带重试关闭，避免两层相乘。请求指定 `retryable=False` 或包含托管工具，即使在首块返回前断线也不自动重发，远端动作可能已经执行。Client 限制整个逻辑请求的时间，直接借用 Endpoint 读流时限制获取流和各次等待。取消会等待资源清理，关闭耗时可能超过请求期限。

`Request.current` 与 `Endpoint.current` 必须在实际发送前返回 `True`，包括等待、重试及协议回退之后。`Request.on_attempt` 是同步观察器，只做计数且不能抛错。它在最终检查后、每次传输或 SDK 调用前运行，无法证明请求已被服务端接收。单次回调对应一次派发。旧 `Transport` 如果额外排队，需要在实际发送前再次调用 `await request.check_access()`，并遵守预算与取消。借用的 SDK 在设置检查、尝试观察或预算时禁用隐藏重试。

当服务明确拒绝 `tool_choice`，无 Token 总限额的请求可以在同一截止时间内改用受限工具表重发一次。该回退会提示无法强制调用。连接池只在当前提供方、地址、凭据、模型和协议下记住拒绝，关闭时清空。两次都计入尝试次数，返回用量来自被接受的协议响应，第一次拒绝是否另收费需核对供应商记录。配置总限额后禁止这种隐式重发。流一旦对外发布任何事件，包括用量，就不重试。

- `Request(token_budget=100, input_reserve=30, max_tokens=80, messages=...)` 的输出上限为 70。若一次可重试失败明确花费 40，下一次先扣 40，再为输入预留 30，输出最多 30。余额不够时停止并返回 `budget`，已发请求缺少可靠用量时停止并返回 `usage_missing`。不准确的输入估算不能保证账单硬上限。
- 单次成功读 `Completion.usage`，分类失败读 `InferenceError.usage`。若任一已发尝试未给完整用量，`total_tokens` 缺失。已知下界保存在 `reported_tokens`。未发出的失败不会使之前的精确计量失效。推理、安全和缓存细项不要重复累加。
- `Client.usage` 是客户端累计收到的已报告数据，不可用并发请求前后的差值代替单次用量。宿主自己重试时从 `None` 开始，每次用 `combine_usage(previous, counts)` 合并，未报告用 `{}`。流中连续的快照不能相加。

## 共享容量与高级扩展

同一容量域使用一个 `RequestQueue(limit=6, background=4)`。在 `async with queue.slot(timeout, priority="background") as remaining` 中，用 `asyncio.wait_for(client.complete(request), remaining)` 包住请求。等待占用超时预算，交互优先级默认为 `interactive`。读流时一直持有名额到流关闭。`queue.snapshot()` 可看两类请求的准入、超时和等待。若业务还使用 Agent 的 `WorkerPool`，分别限制业务工作数和实际出站请求，不要对同一容量重复排队。

独立判断优先用 `decide` 或 `Client.decide`。高级宿主可使用 `endpoint.decide(request, questions)` 取得按名称配对的判断。旧方法在任一题拒答或无效时仍返回 `None`。重试实现见 `src/yawn_inference/retry.py`，协议编解码见 `src/yawn_inference/transport.py` 及[扩展 API](../api/advanced.md)。普通使用只需 `Route`、`complete`，按需增加 `Request`、`Client` 和 `collect_stream`。

## 权限和交付边界

- 用 `Request.output_schema` 配合 `strict_output`。布尔能力未知时不能承诺原生保证。不要同时填写两套输出格式。原生校验后仍要检查拒答、`finish`、数据类约束和业务规则。
- `Completion.parts` 依次携带 Text、Artifact、HostedCall、Invocation、Discovery 或 VideoEvidence。文字回调和图片预览可以先到，应用只在完整结果符合条件后提交。将提交回执和平台送达回执分开记录。投递失败只重试投递。
- `Request.tools` 提供当前作用域的函数，`hosted` 是显式托管授权。模型请求发现时只回填本轮仍获准的名称，用原私有续接生成下一条 assistant 消息。发送列表、真正执行和恢复前再次核权。服务端已执行的记录不得排入本地工具队列。要求逐次审批或严格次数上限的宿主应走直接调用。
- `Client(Provider(...))` 对专用操作复用同一身份的客户端。`Provider.current` 只保留在内存。只读查询可按配置重试，创建、上传、合成及流媒体不自动重放。清理已创建资源时不因本次业务授权撤回而跳过。按结果读取模型 Token、缓存、搜索、抓取、页数、时长、合成计费字符和图片数，按客户端记录尝试。各单位不能相加成 Token。
- 普通生成与远端任务不共享私有状态。`RequestQueue` 只控制实际并发。多个独立任务分别持有自己的额度、所属人、访问检查和成功凭证。

## 哪一方负责关闭

| 资源 | 拥有者与有效期 | 收尾 |
| --- | --- | --- |
| 一次性调用、自建客户端 | 调用本身或 `async with Client(...)` | 先等使用者结束，再关闭。借入的 SDK 和 Client 不由被调函数关闭 |
| `FileRef` 与 `OwnedFile` | 普通引用只借用。上传产生可删除对象。默认到期 3600 秒，`None` 采用服务端保留策略 | 短任务用 `temporary_file`。手动上传要在最后一个消费者结束后 `delete_file` 或设置可接受的过期时间。恢复时检查身份与远端元数据 |
| 向量存储与容器 | `temporary_store` 与 `code_interpreter` 分别创建专用资源。借来的源文件独立管理 | 在上下文内取回需要的结果。退出删除本次创建的资源。连接中断或服务端清理失败时保留 ID 对账 |
| 实时音频 | 每个 `realtime` 会话独立，输入与输出可以并发，由一个消费者接收事件 | 按已播位置截断，丢弃旧回复。断线后不自动补发音频、函数结果或写入 |
| 远端任务 | 服务端可以在客户端超时或关闭后继续工作 | 查询、申请取消并确认终态。对结果与用量做持久幂等处理 |

短期 URL、Base64、容器 ID 和私有续接不应写入永久聊天历史。附件由宿主管理持久副本和授权。`RemoteJob.dumps()` 只适合可信的私有存储，保留标识、归属、额度与必要清单，不包含原文、响应、凭据或回调。`RemoteJob.load` 重新核对所有者和总输出预算，状态从未知开始。

`consume` 要求空闲 SQLite 连接。同步回调只在同一事务内写业务表，不能自行提交或执行外部动作。回执按所有者、远端任务和条目联合去重。带有用量的非成功结果也可记录，但不调用成功回调。需要对外发布时，在同一个事务写待发送表，由宿主使用幂等键交付。远端服务不受本地事务控制。

## 服务绑定与恢复

1. `Provider` 是配置值。内置预设只提供默认地址和已实现的操作。`route` 决定生成协议、模型、模态许可和功能上限。`route.capabilities` 在本地计算，原 `model_capabilities` 只描述自动识别部分。显式兼容网关可声明协议，已识别的冲突会拒绝，模型 limits 不能开通未知功能。工具许可与动态授权单独核对。
2. 生成、流和决定从路由表借用 SDK 客户端。`Client.decide` 保留原始证据，编码前才选择数组或按名协议。旧 Endpoint 接受预编码数组并保守读取整批。专用 HTTP 操作用 `Client(provider)` 的惰性连接，不与别的配置共享认证。服务操作统一处理超时、重试与计量。自定义 Transport 只实现 complete，仍须遵守 Request 限制。
3. 资源使用原端点地址与凭据摘要，另验 owner。续接与审批还约束模型、协议和授权范围。指纹只用于核对，不能代替权限检查或密钥存储。不要把客户端、服务配置或消息正文写入公开日志。切换网关、换密钥或变更租户时重新取得授权和文件，旧待办在原绑定下结清。
4. 查询请求次数、结果条数、实际报告的用量分别记录。缺失报告保持未知，取消或失联不表示未收费。返回前发现撤权时阻止交付，已报告用量仍须结算。
