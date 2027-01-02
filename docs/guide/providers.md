# 按操作选择服务

只接新生成协议请看[从一个函数开始](protocols.md)。内置模型示例安装 `yawn-inference[openai]`，直接 HTTP 的网页检索和 OCR 只需基础包，在仓库或解压的源码包根目录执行。凭据仅从环境读取。运行会把明确传入的内容发送给对应服务，可能产生费用。本地测试使用合成对端。

## 一份配置处理多种操作

下面的程序需要 `DEEPSEEK_API_KEY` 和命令行指定的本地 PDF。它发出一次生成、一次直接检索和一次 OCR，文件全文与两个问题会发往 DeepSeek，三项均可能计费。保存为 `read_notice.py` 后运行 `python read_notice.py notice.pdf`。不需要文件时去掉 OCR 调用和对应的打印。

```python
import asyncio
import os
import sys
from pathlib import Path

from yawn_inference import Client, Provider, ocr, search


async def main():
    service = Provider("deepseek", os.environ["DEEPSEEK_API_KEY"])
    chat = service.route("deepseek-flash", api="responses")
    async with Client(chat) as client:
        print((await client.complete("一句话解释异步上下文管理器。")).text)
        hits = await search(client, "Python async with", limit=3)
        print([h.source.title for h in hits.hits])
        doc = await ocr(client, Path(sys.argv[1]))
        print(doc.pages[0].text)


asyncio.run(main())
```

要在同一上下文切换模型，先用原来的 `service.route(...)` 选择另一个已核实的模型，调用 `await client.complete(text, route=other)`。不预设默认模型时可以用 `Client(service)`，每次生成都需指定 `route=chat`。多服务应用应为各服务显式创建客户端。只借用宿主 SDK 的接法见[连接生命周期](../architecture/lifecycle.md)。

## 批量判断

设置 `OPENROUTER_API_KEY`，运行 `python examples/router_decisions.py`。程序把订单问句和一个判断题发给 [OpenRouter](https://openrouter.ai/docs/guides/features/decisions)，打印类型、概率和报告的用量，拒答时值为 None。它把单条用户输入放入 state，支持文本、JSON、显式授权的行内图片。角色历史、问题图片、显式缓存边界和含媒体歧义的 JSON 数组会提前拒绝。choice 的不透明键按题还原为字符串或布尔值。多选不会被压成单选。score 对应零基量表，缺少分布或置信度时 select 弃权。

[OpenAI](https://developers.openai.com/api/docs/guides/decisions) 使用 `Provider("openai", key).route("gpt-6-luna")`，最多 400 题。支持 system、工具历史、JSON、图像与缓存前缀。[RouteLLM](https://api.abacus.ai/help/route-llm/decisions) 使用 `Provider("routellm", key).route("gpt-6-luna")`，同一编码器，最多 10 题，仅用户文本和内联图片，jev-latest 限文本。兼容端点可以指定 `decisions="openai", max_questions=10`。超限报 question_limit_10，不分批，不调用聊天。原 Endpoint.decide 仍使用原生数组，部分拒答或无效整批返回 None。

## 直接搜索

设置 `PERPLEXITY_API_KEY`，运行 `python examples/perplexity_search.py`。仅发送搜索词与返回条数，按原顺序打印最多三条标题、URL 和片段。替换成 `Provider("deepseek", os.environ["DEEPSEEK_API_KEY"])` 即可复用消费代码。网页属于不可信资料，不能授权工具。直接搜索和 fetch 均不调用生成模型。模型自主联网须单独向 Request 提供 web_search 授权。

[Perplexity 网页搜索](https://docs.perplexity.ai/api-reference/search-post) 支持单条 1～8192 UTF-8 字节、1～20 条结果。本绑定拒绝图片、区域、强制全文、原问题和 fetch。没有计量字段时 usage 为空，成功请求仍可能收费。[DeepSeek Search](https://api-docs.deepseek.com/zh-cn/guides/search/) 支持 1～50 条、图文、原图与来源页、图片区域和约七天的临时链接。成功且非空计一次。[Fetch](https://api-docs.deepseek.com/zh-cn/guides/fetch/) 仅正文成功计一次。

## 按页读取

设置 `MISTRAL_API_KEY`，运行 `python examples/mistral_ocr.py sample.pdf`，请使用获准外发的 PDF、PNG 或 JPEG。整个文件以 Base64 内联发往 [Mistral OCR](https://docs.mistral.ai/api/endpoint/ocr)，本库限制原始文件不超过 50,000,000 字节。打印原文档的零基页码与 Markdown。PDF 可指定 `pages=(0, 3)`，仍会发送原文件。没有报告页数则不计入 usage。缺少 ID、置信度或结束原因时返回 None，只有 `page.truncated is False` 才明确表示完整。

换成 `await ocr(Provider("deepseek", key), path)` 可直接识别纯文本，省略 model 和 pages。可显式指定 `purpose="rich_layout_recognition"` 保留布局标记。[直接 OCR](https://api-docs.deepseek.com/zh-cn/guides/ocr/) 接收最大 100 MiB、1,000 页，参考 Token 使用 reference_ 前缀。它不会创建 [Files](https://api-docs.deepseek.com/zh-cn/guides/files_api/) 引用。上传、临时文件和删除的权限单独检查。

## 一处更换绑定

下面的函数可直接放进应用。传入四个独立的配置，只有对应操作会使用它。`chat` 与 `judge` 为 Route，`web` 与 `reader` 为 Provider，先用 `bindings` 组装，再调用 `await collect(*bindings(ai, router, web, reader), path)`。`path` 是获准发送的文件路径。示例会产生四个独立的外部请求，各自可能计费。文档和搜索结果留在调用方，无自动转发。

```python
from functools import partial
from yawn_inference import Question, complete, decide, ocr, search


async def collect(chat, judge, web, read, path):
    answer = await complete(chat, "用一句话说明退货条件。")
    judgment = await decide(
        judge, "我要退货", questions=[Question("return", "是否申请退货？")]
    )
    links = await search(web, "退货规则", limit=3)
    document = await read(path)
    return (
        answer.text,
        judgment["return"].value,
        [h.source.url for h in links.hits],
        [(p.index, p.text, p.truncated) for p in document.pages],
    )


def bindings(ai, router, web, reader):
    chat = ai.route("gpt-6-luna", api="responses")
    judge = router.route("typesafe/jev-1.14")
    read = partial(ocr, reader, model="mistral-ocr-latest")
    return chat, judge, web, read
```

用 `ai.route("gpt-5.4", api="responses")` 替换 chat，只影响生成。web 可传 Perplexity 或 DeepSeek。切换成 DeepSeek OCR 时只把 read 换为 `partial(ocr, reader)`，无需虚构模型。已有长期 Client 可替换对应的服务对象。

## 自建网关

仅在已确认网关实现 Responses 严格 Schema 时，设置 `GATEWAY_BASE_URL`（含版本路径的 HTTPS 地址）、`GATEWAY_API_KEY` 和 `GATEWAY_MODEL`。运行 [python examples/gateway.py](../../examples/gateway.py)，发送一句提取指令与对象约束，预期收到含 city 字段的 JSON。请求调用网关的计费模型。`generation` 描述已核实的端点上限，`route(..., limits=...)` 只收紧，`tools`、`modalities`、`owner` 和动态授权仍生效。换到未核实的网关时去掉声明，严格模式会在未知时拒绝。

## 只实现 OCR

[python examples/custom_ocr.py sample.pdf](../../examples/custom_ocr.py) 需要 `OCR_BASE_URL`、`OCR_API_KEY` 和符合该私有契约的服务。客户端使用 Bearer 认证，向基址下的 `/read` POST 完整 PDF 字节，用 X-Document 传百分号编码的文件名。响应应含 `sheets` 数组，每项有从 1 开始的 `number` 与字符串 `body`。运行后按原页顺序打印零基页码与正文。费用依私有服务约定，使用受信的 HTTPS 地址和允许外发的文件。此接口没有中转或自动发现。

只需 `Provider("archive", key, base_url=url, ocr=read_pages)`。异步函数只收发协议并返回 OCRPage 序列。不要关闭借用的 HTTP 客户端或自行重试。公共入口检查文件名与大小、授权、超时、页码和排序。自定义读取器不伪造文档 ID、计量和结束原因。

## 只接一个操作

应用只要提供一个异步函数。下面两条命令可在源码包根目录独立运行，使用 `127.0.0.1`、合成数据和本地凭据，不外发、不计费。测试中的服务依据收到的请求实时返回结果。已有线上协议时请先核实请求大小、保密和计费，再用真实地址、凭据和授权检查替换测试配置。

```powershell
python -m unittest discover -s tests -p test_operations.py -k web_only
python -m unittest discover -s tests -p test_operations.py -k judge_only
```

**只接网页搜索。** [完整实现](../../tests/catalog.py)用 `http.post("/lookup", ...)` 提交搜索词和条数。将每行网址、标题、片段映射到 `Hit(Source(url, title, snippet), ())`，按原顺序返回 `SearchResult(tuple(hits), usage)`。接入只需 `Provider("catalog", key, base_url=url, search=lookup)`，随后调用 `await search(service, query, limit=3)`。无需提供模型、图片检索或抓取函数。

**只接批量判断。** [完整实现](../../tests/ballot.py)直接读取原始证据和 Question 元组，通过 `Provider("judge", key, base_url=url, decisions=vote, max_questions=4)` 接入，再用 `await decide(service.route("rater"), text, questions=questions)`。原始证据类型由 `yawn_inference.decisions.Evidence` 描述。示例协议只支持纯字符串，遇到角色、工具历史、图片、JSON 或缓存边界会在 HTTP 请求前拒绝。将命名结果按原生类型装入 `Decision(tuple(answers), usage)`，保留拒答。每道题必须有唯一对应的答案，缺值返回 invalid。库会检查分布、选项和分值并恢复题序。返回的 `attempts` 由调用方的实际尝试次数决定。

回调借用已带认证的 HTTP 客户端。只访问该服务的相对路径，不关闭连接，不把令牌或响应正文装进异常，不补发模型请求。用量键为非空名称，值为非负整数，`attempts` 由库保留。服务未给用量时返回 `{}`，请求仍可能计费。服务已经报告费用后解析失败时可抛出 `InferenceError("invalid_decision", usage=usage)`。凭据和数据只能交给自己信任的函数。

[混合测试](../../tests/test_operations.py)用同一绑定执行搜索、判断、OCR 和聊天，单独把搜索换成 Perplexity。其余三项仍使用原协议、原权限和原模型。
