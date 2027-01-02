# 从一个异步函数接入模型

[请求与连接](../api/core.md) · [工具往返示例](../../examples/protocol.py) · [其他操作](providers.md#只接一个操作)

安装 `python -m pip install "yawn-inference==0.1.17rc4"` 后即可运行下面的程序。它在进程内把英文转换为大写，不访问网络。

```python
import asyncio

from yawn_inference import Client, Completion, Prompt, Provider, complete


async def upper(prompt: Prompt) -> Completion:
    return Completion(prompt.turns[-1].text.upper())


async def ask(route, text):
    return (await complete(route, text)).text


async def main():
    route = Provider("uppercase-v1", complete=upper).route("letters")
    print(await ask(route, "hello"))
    async with Client(route) as client:
        print((await client.complete("again")).text)


asyncio.run(main())
```

结果是 `HELLO` 和 `AGAIN`。换到另一个支持文本生成的模型时，只替换创建 `route` 的那一行。`complete` 负责单次调用的收尾，`Client` 复用按需创建的连接。只提供 `complete=` 时，读流会得到 `unsupported_stream`，不会偷偷调用单次函数。

## 按目标服务的说明写收发代码

假设你的服务只收一行文字。对 `/render` 发 POST，使用 `X-Workspace` 验证身份。正文是 `{"engine":"letters","line":"hello","limit":12}`。成功时返回 `{"answer":"HELLO","units":1}`，忙时返回 `{"problem":"busy"}`。下面的实现只支持这一份约定。运行前需要设置 `RENDER_URL` 和 `RENDER_TOKEN`，并确认测试服务允许接收这些数据。没有该服务时可先运行上面的本地函数和下方菜单程序。

```python
import asyncio
import os

from yawn_inference import Completion, InferenceError, Prompt, Provider, complete


async def render(p: Prompt) -> Completion:
    if (p.http is None or len(p.turns) != 1 or p.turns[0].role != "user"
            or not isinstance(p.turns[0].content, str) or p.temperature is not None
            or p.output_schema is not None):
        raise InferenceError("unsupported_input")
    body = {"engine": p.model, "line": p.turns[0].text, "limit": p.max_tokens}
    response = await p.http.post("/render", json=body)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise InferenceError("invalid_response")
    if data.get("problem") == "busy":
        raise InferenceError("server")
    if not isinstance(data.get("answer"), str) or "problem" in data:
        raise InferenceError("invalid_response")
    usage = {"units": data["units"]} if "units" in data else {}
    return Completion(data["answer"], usage=usage)


service = Provider(
    "render-v1", os.environ["RENDER_TOKEN"], base_url=os.environ["RENDER_URL"],
    auth_header="X-Workspace", complete=render,
)
print(asyncio.run(complete(service.route("letters"), "hello")).text)
```

`Prompt` 由库构造。`turns` 是按时间排列的 `Turn`，`turn.parts` 按原顺序给出 `Text`、`Media` 或 `Invocation`，`turn.text` 只读正文。协议支持的选项由实现负责编码。遇到无法等价表达的输入要拒绝。上例的 `limit` 可为空，`units` 是服务报告的次数，不能当作 token。回调只做一次协议操作，避免自行重试。库把普通异常分类为 `InferenceError`，自定义错误用固定的 `kind`。不要把消息、服务端原文、URL 或私有标记写进异常。

- 省略 `base_url` 时，`p.http` 为 `None`。可以直接计算，或用闭包借用应用持有的连接，应用负责释放。
- 提供 `base_url` 时，`Client` 持有 `httpx.AsyncClient`。不要关闭或保存它。只访问受信任的相对路径。省略密钥时不添加认证头。有密钥时默认 Bearer，指定 `auth_header` 后只在该头放入原值。签名认证可省略密钥，在闭包中签署本次请求，此时请用 `owner` 区分实际身份。
- 函数是受信任的应用代码，可以接触输入和连接。服务返回值不可信。检查类型、大小与业务范围。`on_attempt` 在紧靠回调入口时执行，统计派发次数，不能证明远端收到请求。`current` 必须返回 `True`。库在派发前和交付前检查，回调若在发送前另行排队，需自行保证权限仍有效。
- 独立协议用稳定、带版本的 `Provider.name` 标识语义。协议变更或恢复规则不兼容时换名。不要用内置服务名或内置官方地址来声明新协议。`Client({"default": a, "other": b})` 可用 `route="other"` 切换。已有 `transport=` 只作用于唯一或默认旧路由，显式绑定的操作优先。

## 流式、工具和状态

运行 `python examples/protocol.py`。它只绑定 `stream=quotes`，首轮请求茶和咖啡的单价，调用方检查参数并从价目表读取数值。再次提交后应得到 6 元和 12 元。接着演示提前关闭和撤权。源码中的 `prices` 是业务数据，模型永远只收到获准返回的结果。

1. 声明 `ModelCapabilities(functions="enabled")`，并把可用的 `Tool(name, description, parameters)` 放进本轮 `Request.tools`。收紧路由用 `tools=False` 或 `limits=`。具体选择可传同一个 `Tool`。模型提出调用不代表获得了执行权限。
2. 实现异步生成器，逐次读取上游事件并 `yield Delta(...)`。文本写入 `text`，每个调用占用从零连续编号的 `index`，首次填 `call_id`。同一调用的 `name` 和 `arguments` 是按到达顺序拼接的片段。原生参数是对象时用 `json.dumps` 编码一次。终态的 `parts` 可提供权威内容顺序，调用必须与片段一致。
3. 最后发一次 `finish="tool_calls"` 或 `"stop"`，可同时给出 `continuation`。拒答用 `"content_filter"`，截断用 `"length"`。中断直接抛错。库会读到正常结束、关闭流、校验许可与完整性后才交付成功终态。任何增量都只是预览。使用 `await collect_stream(...)` 取得完整的 `Completion`，只从它的 `calls` 执行业务动作。手动提前退出要用 `contextlib.aclosing`。
4. 逐个核对调用名、参数、权限及是否已经执行。用 `result.turn()` 接回上轮助手内容，随后给每项调用追加 `Turn("tool", result_text, call.id)`。私有续接只在匹配的模型、协议、凭据、代理、主体、授权和调用下交还原实现。换绑定时重建公开历史，不得复制私有标记。进程间恢复须另用业务快照，`continuation` 只供本次运行使用。

## 额度和错误

`Delta.usage` 默认是到当前为止的快照，`incremental=True` 表示本块新增量。同一指标采用非负整数。同次尝试内，累计总量倒退会触发 `invalid_usage`，之前的计量仍保留。整次准确总量用 `total_tokens`，或提供 `prompt_tokens` 和 `completion_tokens`。缺报保留空字典，真实的零用 `{"total_tokens": 0}`。失败时在 `InferenceError(kind, usage=...)` 带上本次尝试最后已知的快照。跨尝试缺少准确总量时，`reported_tokens` 只表示已知部分。`Client.usage` 累计已收到的计量。

`Client(retries=n)` 默认不重试。允许重试时，共用一次逻辑请求的截止时间。已经交付任意事件、收到终态、有托管副作用或指定 `Request(retryable=False)` 后不再重发。存在 `token_budget` 时须从剩余额度扣除已知费用并重新留出 `input_reserve`。无法确定消耗时停止，不能按零继续。该预算限制可提供的额度，不能阻止服务谎报用量或保证最终账单。

`output_schema` 是业务约束。只有明确声明 `json_schema=True` 且真正实现了服务端约束的协议才能接收 `strict_output=True`。应用仍须验证返回值。`thinking`、`reasoning_effort`、`extra_body`、`response_format`、托管工具和远端工具搜索保留在原生入口，直接切到独立协议会提前报错。文件引用也不能跨服务透传。
