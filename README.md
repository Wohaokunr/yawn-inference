# YawnInference

用 `await complete(route, text)` 发出一次模型请求。做判断、检索、转写、OCR 或生成图片时可以直接调用相应函数。Python 3.10 及以上，独立使用，无需安装 YawnAgent。

## 安装

当前候选版本为 **0.1.17rc4**。基础安装可直接绑定本地函数和独立协议，不会安装厂商 SDK。

```powershell
python -m pip install "yawn-inference==0.1.17rc4"
python -m pip check
```

如果要用内置模型生成或判断，包括 OpenAI、DeepSeek、OpenRouter 和 RouteLLM，请直接安装扩展。旧项目升级时也要加上 `[openai]`。使用源码时对应 `python -m pip install ".[openai]"`。

```powershell
python -m pip install "yawn-inference[openai]==0.1.17rc4"
```

## 第一次调用

在运行进程的环境中设置 `OPENAI_API_KEY`。以下代码会发送一次真实请求，可能计费。模型名按示例配置，实际可用性取决于账号和服务端。

```python
import asyncio
import os

from yawn_inference import Provider, complete

service = Provider("openai", os.environ["OPENAI_API_KEY"])
chat = service.route("gpt-6-luna", api="responses")
answer = asyncio.run(complete(chat, "翻译成英文：图书馆本周六上午九点开门。"))
print(answer.text)
```

## 从一条通知到持续处理

保留上面的 `service` 和 `chat`。处理多条通知时，把单次调用改为以下循环，每条通知只发一次请求。可直接运行 `python examples/complete.py "周三闭馆" "周四开门"`。两条内容将发送给 OpenAI，按实际请求计费。

```python
from yawn_inference import Client


async def translate(notices):
    async with Client(chat) as client:
        for text in notices:
            answer = await client.complete("翻译成英文：" + text)
            print(answer.text)


asyncio.run(translate(["周三闭馆", "周四开门"]))
```

[完整程序](examples/complete.py) · [中文手册](docs/README.md) · [API](docs/api/README.md) · [模型与能力](docs/research/README.md) · [从上一候选升级](docs/releases/README.md)

## 换成你自己的协议

只需要单次生成时，给 `Provider` 一个异步函数即可。下面的例子只需要基础包。

```python
import asyncio

from yawn_inference import Completion, Prompt, Provider, complete


async def upper(prompt: Prompt) -> Completion:
    return Completion(prompt.turns[-1].text.upper())


route = Provider("uppercase-v1", complete=upper).route("letters")
print(asyncio.run(complete(route, "hello")).text)
```

接入其他服务后，业务层仍读 `(await complete(route, text)).text`。按需添加 `stream=`，不要求地址、密钥或继承。参阅[从零接入](docs/guide/protocols.md)和[离线工具往返、流关闭与撤权](examples/protocol.py)。

## 单独选择服务

同一把密钥和同一地址只需创建一个 `Provider`。用 `provider.route("模型名", api="responses")` 选择模型。已有的 `Route(model, base_url, key)` 可以保留。每个操作只使用传入的路由或服务。普通对话不会探测能力或预先发起分类、搜索和 OCR。

[按操作选服务](docs/guide/providers.md) · [OpenRouter 判断](examples/router_decisions.py) · [Perplexity 检索](examples/perplexity_search.py) · [Mistral 识别](examples/mistral_ocr.py) · [私有网关](examples/gateway.py) · [自定义 OCR](examples/custom_ocr.py) · [只接一个操作](docs/guide/providers.md#只接一个操作)

## 按任务选择入口

| 目标 | 入口 | 结果 |
| --- | --- | --- |
| 一次生成、流式或原生约束 | `complete`、`Client.stream`、`Request(output_schema=…)` | `Completion.text` 和有序 `parts` |
| 对一份证据提多个问题 | `decide` | 逐题判断、拒答、可用的概率分布和整批用量 |
| 直接获取资料 | `search`、`fetch`、`ocr`、`embed`、`Knowledge.search` | 图文、正文、逐页结果、向量或原文片段 |
| 让模型选择工具 | `Request.hosted`、`tool_search` | 区分托管记录、待回填的工具发现和本地调用 |
| 语音、图片或视频 | `transcribe`、`synthesize`、`realtime`、`image`、`analyze_video` | 转写、合成产物、双向事件、图片或实际读取的帧证据 |
| 跨进程任务 | `background`、`submit_batch`、`RemoteJob.load` | 可恢复的远端标识、状态和逐项结算 |

单次入口负责关闭自建连接。长期服务可以传入 `Client`。`Route` 用于选择生成模型，`Provider` 用于专用端点。对话默认不创建远端任务。工具提议不会在本机自动执行。需要会话、工具审批和协作时，使用 [YawnAgent](https://github.com/Wohaokunr/yawn-agent)。

双向语音、OpenAI 朗读和 DeepSeek 分段合成还需安装实时扩展。无需安装麦克风、播放器或视频解码器。

```powershell
python -m pip install "yawn-inference[realtime]==0.1.17rc4"
python -m pip check
python -m unittest discover -s tests
```

从源码目录运行上面的测试命令。离线测试使用本地传输。`examples/protocol.py` 可以离线运行，其余在线示例会发送真实数据并可能计费，请先读[运行条件](docs/guide/README.md)。使用 `uv build --out-dir dist/new-build` 可将新构建放在另一个空目录中。

[变更记录](CHANGELOG.md) · [Apache-2.0](LICENSE) · [来源](ORIGIN.md)
