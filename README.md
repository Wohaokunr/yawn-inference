# YawnInference

向模型发送一次请求只需要 `Route` 和 `complete`。需要 Python 3.10 及以上。安装本示例使用的[预发布版](https://pypi.org/project/yawn-inference/0.1.16rc1/)，请指定版本。

```bash
python -m pip install "yawn-inference==0.1.16rc1"
```

在运行进程的环境中设置 `OPENAI_API_KEY`。以下代码会发送一次真实请求，可能计费。模型名按示例配置，实际可用性取决于账号和服务端。

```python
import asyncio
import os

from yawn_inference import Route, complete

apikey = os.getenv("OPENAI_API_KEY")
if not apikey:
    raise RuntimeError("请设置 OPENAI_API_KEY")

route = Route(
    model="gpt-6-luna",
    base_url="https://api.openai.com/v1",
    key=apikey,
    api="responses",
)


async def main():
    result = await complete(route, "翻译成英文：图书馆本周六上午九点开门。")
    print(result.text)


asyncio.run(main())
```

可直接运行 [examples/complete.py](https://github.com/Wohaokunr/yawn-inference/blob/v0.1.16rc1/examples/complete.py)。传入字符串时，`complete` 创建一条用户消息。传入 `Request` 时沿用原生选项。两个入口使用同一条传输路径，成功、超时、异常和取消都会关闭本次调用拥有的客户端。返回值为 `Completion`，其中 `calls` 只是工具提议。若要自动运行工具和管理会话，见 [YawnAgent](https://github.com/Wohaokunr/yawn-agent)。

## 请求与连接

- `Route(model, base_url, key, api="chat", proxy=None, modalities=frozenset({"text"}), tools=True)` 是不可变配置。明确选择 `"chat"` 或 `"responses"`。实例的文本表示隐藏密钥、代理和服务地址。不要导出、记录或序列化含凭据的整个配置。
- `await complete(route, request)` 适合单次调用。密集调用使用 `Client`，在服务启动时创建、停服时等待所有任务结束再关闭。每次 `Client.complete` 或 `Client.stream` 都使用独立的请求状态，连接池按提供方、服务地址、凭据、代理和重试选项隔离。
- 已有 SDK 连接时可借用 `Endpoint(sdk_client, model, timeout, responses=False)`。一个 Endpoint 同时只能处理一次交换，重叠调用会抛出 `InferenceError("endpoint_busy")`。`params`、`response`、`result`、`usage` 和 `first_text_seconds` 只代表最近一次交换，可能含私有信息。并发请求各建一个 Endpoint。原 SDK 连接由宿主关闭。

下例单独保存为仓库根目录的 `stream.py`。示例从上面的文件复用模型配置，只发送一次流式请求。

```python
import asyncio

from examples.complete import route
from yawn_inference import Client, Request, collect_stream


async def display(text: str) -> None:
    print(text, end="", flush=True)


async def main():
    request = Request(
        ({"role": "user", "content": "用一句话概括春天。"},),
        max_tokens=512,
    )
    async with Client({"default": route}, timeout=45, retries=0) as client:
        answer = await collect_stream(client.stream(request), on_text=display)
    print("\n", answer.finish, answer.usage)


asyncio.run(main())
```

`collect_stream` 按到达顺序等待回调，关闭提前结束的流，收齐函数参数并核对结束标记。`StreamCollector` 供需要逐个处理 `Delta` 的宿主使用。Chat 的结束标记之后仍可能有用量事件。Responses 的完成事件之后会继续读到 SDK 流结束，让 HTTP/1.1 连接可以复用。此时若又收到内容会报 `stream_after_finish`。这一等待仍受截止时间限制。Responses 的最终正文可补齐预览遗漏的后缀，和已发文字冲突时抛出 `stream_mismatch`。仅在成功收集完整结果后处理工具。中途失败的预览不能作为成功交付。

## 请求选项和协议

| 选项 | 实际行为 |
| --- | --- |
| `max_tokens` | 正整数，Chat 使用原字段，Responses 转成 `max_output_tokens`。不会自行抬高到供应商要求的最小值 |
| `tools`、`tool_choice` | 只接收本次声明且允许的函数名。指定函数必须位于工具表中。`none` 或无工具时拒绝意外调用。仍需由应用验证参数、权限和业务结果 |
| `response_format` | Responses 转为 `text.format`，支持 `json_schema` 的命名和约束。原生 DeepSeek Chat 只支持其约定的 JSON 格式 |
| `temperature`、`reasoning_effort` | Chat 发送相应参数。Responses 映射至 `reasoning.effort`，仅显式为 `none` 时附带温度，其余情况告警。请核实目标模型是否接受 |
| `thinking`、`extra_body` | 不支持的 Responses 思考开关会提示。保留其余提供方扩展。禁止覆盖模型、输入、工具、选择、流或存储控制。显式或预算导出的输出上限也不可用 `max_tokens`、`max_completion_tokens`、`max_output_tokens` 覆盖 |
| 图片、文件、音频 | 在 Route 和 Request 的 `modalities` 中声明所需能力。Responses 将图片和文件转为 `input_image` 和 `input_file`，拒绝 `input_audio`。音频应选支持该格式的 Chat 服务。文件 ID 限来源账号 |
| continuation | `assistant_payload` 可携带原始私有续接。协议、凭据、模型或已公开文本和调用不匹配时，不能沿用私有回放。不要把续接、推理内容或请求体写入日志或检查点 |

在官方 DeepSeek HTTPS 根地址、`/v1` 或 `/beta` 上，`model_capabilities` 结合地址和模型 ID 识别 Flash、相应别名和 V4 Pro。强制 Chat 工具会关闭思考，部分采样值会被调整或忽略并发出诊断。`json_object` 需要在提示中说明 JSON，空对象文本或无效 JSON 不会作为已验证文字发布。文件、语音等专用接口见 [deepseek.py](https://github.com/Wohaokunr/yawn-inference/blob/v0.1.16rc1/src/yawn_inference/deepseek.py)。库不自动探测、上传、切换模型或替换目标地址。

## 重试、撤权和计量

`Client(retries=0)` 默认不做库级重试。`retries=n` 表示第一次发送之后最多再试 n 次可重试错误。SDK 自带重试关闭，避免两层相乘。Client 限制整个逻辑请求的时间，直接借用 Endpoint 读流时限制获取流和各次等待。取消会等待资源清理，关闭耗时可能超过请求期限。

`Request.current` 与 `Endpoint.current` 必须在实际发送前返回 `True`，包括等待、重试及协议回退之后。`Request.on_attempt` 是同步观察器，只做计数且不能抛错。它在最终检查后、每次传输或 SDK 调用前运行，无法证明请求已被服务端接收。自定义 `Transport` 自行排队或重试时必须再次调用 `await request.check_access()`，并遵守预算与取消。借用的 SDK 在设置检查、尝试观察或预算时禁用隐藏重试。

当服务明确拒绝 `tool_choice`，无 Token 总限额的请求可以在同一截止时间内改用受限工具表重发一次。该回退会提示无法强制调用。连接池只在当前提供方、地址、凭据、模型和协议下记住拒绝，关闭时清空。两次都计入尝试次数，返回用量来自被接受的协议响应，第一次拒绝是否另收费需核对供应商记录。配置总限额后禁止这种隐式重发。流一旦对外发布任何事件，包括用量，就不重试。

- `Request(token_budget=100, input_reserve=30, max_tokens=80, messages=...)` 的输出上限为 70。若一次可重试失败明确花费 40，下一次先扣 40，再为输入预留 30，输出最多 30。余额不够时停止并返回 `budget`，已发请求缺少可靠用量时停止并返回 `usage_missing`。不准确的输入估算不能保证账单硬上限。
- 单次成功读 `Completion.usage`，分类失败读 `InferenceError.usage`。若任一已发尝试未给完整用量，`total_tokens` 缺失。已知下界保存在 `reported_tokens`。未发出的失败不会使之前的精确计量失效。推理、安全和缓存细项不要重复累加。
- `Client.usage` 是客户端累计收到的已报告数据，不可用并发请求前后的差值代替单次用量。宿主自己重试时从 `None` 开始，每次用 `combine_usage(previous, counts)` 合并，未报告用 `{}`。流中连续的快照不能相加。

## 共享容量与高级扩展

同一容量域使用一个 `RequestQueue(limit=6, background=4)`。在 `async with queue.slot(timeout, priority="background") as remaining` 中，用 `asyncio.wait_for(client.complete(request), remaining)` 包住请求。等待占用超时预算，交互优先级默认为 `interactive`。读流时一直持有名额到流关闭。`queue.snapshot()` 可看两类请求的准入、超时和等待。若业务还使用 Agent 的 `WorkerPool`，分别限制业务工作数和实际出站请求，不要对同一容量重复排队。

高级宿主可使用 `endpoint.decide(request, questions)` 取得按名称配对的判断。自有重试流程见 [retry.py](https://github.com/Wohaokunr/yawn-inference/blob/v0.1.16rc1/src/yawn_inference/retry.py)，协议编解码见 [transport.py](https://github.com/Wohaokunr/yawn-inference/blob/v0.1.16rc1/src/yawn_inference/transport.py)。普通使用只需 `Route`、`complete`，按需增加 `Request`、`Client` 和 `collect_stream`。

## 本地构建

```bash
uv build --out-dir dist/rc1
python -m pip install dist/rc1/yawn_inference-0.1.16rc1-py3-none-any.whl
python -m unittest discover -s tests
```

测试使用受控响应和本地传输，不需要真实密钥。`python examples/complete.py` 会发出真实请求，独立于测试。

[变更记录](https://github.com/Wohaokunr/yawn-inference/blob/v0.1.16rc1/CHANGELOG.md) · [Apache-2.0](https://github.com/Wohaokunr/yawn-inference/blob/v0.1.16rc1/LICENSE) · [来源](https://github.com/Wohaokunr/yawn-inference/blob/v0.1.16rc1/ORIGIN.md)
