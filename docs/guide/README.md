# 从一次调用到跨进程任务

[手册](../README.md) · [API](../api/README.md) · [支持范围](../research/README.md)

先完成[安装](../../README.md)。内置生成需要 `[openai]`，实时声音使用 `[realtime]`。没有密钥可以先运行[本地生成与工具示例](protocols.md)。以下每个 Python 代码块都可单独保存运行。在线示例需要当前进程已有对应服务的环境变量。它们会向指定的外部服务发送内容，可能涉及模型、存储、检索或多媒体费用。请使用自己获准处理且可外发的材料。示例中的 `personal` 仅适用于个人进程，多用户服务需要从可信身份生成独立的 `owner` 并传入动态授权检查。

## 问一次，还是判断多件事

只生成文字时，运行 `python examples/complete.py` 即可。命令行传入多条文字时共用一个客户端。见[同一服务生成、搜索和读文件](providers.md#一份配置处理多种操作)以及[只接搜索或判断](providers.md#只接一个操作)。想边收边显示，见[流式示例](../architecture/lifecycle.md)。若同一份证据有多道互相独立的问题，可以把它们放进一次 Decisions 请求。

```python
import asyncio
import os

from yawn_inference import Question, Route, decide


async def main():
    route = Route(
        "gpt-6-luna",
        "https://api.openai.com/v1",
        os.environ["OPENAI_API_KEY"],
        api="responses",
    )
    result = await decide(
        route,
        "周六图书馆几点开门？",
        questions=[
            Question("ask", "这句话在直接提问吗？"),
            Question("next", "下一步需要什么？", choices=("查资料", "等待")),
            Question("detail", "问题有多具体？", levels=("含糊", "一般", "明确")),
        ],
    )
    for answer in result.answers:
        print(answer.name, answer.type, answer.value, answer.probabilities)
    print(result["next"].select(margin=0.15, confidence=0.7) or "等待")
    print(result.attempts, result.usage)


asyncio.run(main())
```

第一题的值是概率，第二题可按阈值放弃选择，第三题是评分。`select` 只用于 choice。这里的阈值由示例选择。51% 和 49% 的差距不足 0.15，会等待。对生成结果的验收依赖新证据，应单独提问。输入图通过带图片模态的 Route 和 Request 提供，JSON 对象或对象列表可以直接交给 `decide`。不要把密钥、私有思考或工具定义当证据。

## 直接取得资料

下面的程序从 DeepSeek 请求至多三个网页结果，再找至多三张图片。只打印来源页和当前有效的展示地址，不访问返回的站点，不调用生成模型。

```python
import asyncio
import os

from yawn_inference import Client, Provider, search


async def main():
    provider = Provider("deepseek", os.environ["DEEPSEEK_API_KEY"])
    async with Client(provider) as client:
        for images in (False, True):
            result = await search(client, "玄武岩柱状节理", images=images, limit=3)
            for hit in result.hits:
                print(hit.source.title, hit.source.url)
                if hit.image and hit.image.display_url:
                    print(hit.image.display_url)
            print(len(result.hits), result.usage)


asyncio.run(main())
```

改成 `await search(client, image=photo.read_bytes(), limit=3)` 会上传 Path 指向的查询图，可附加 `query` 和 `region=Region(0.1, 0.1, 0.9, 0.9)`。原图地址或缩略图可能缺失。内容获取可传 `content=True` 或确认来源后用 `fetch` 抓取指定网页。应用若要求特定来源，必须自己校验 URL 和最终内容。

希望模型自己联网时，按[能力表](../research/README.md)选择 `Request.hosted` 中的 `web_search`。先检查 `result.searched`，再处理 `Text.citations`。对每段原始文本分别切片，由展示层转义并链接 `citation.source.url`。检索到的图片、出处、托管执行和最终答案分属不同类型。需要严格提取且联网工具与格式冲突时，先直接检索，再将获准文字作为数据交给带 `output_schema` 的请求。

## 文件和语音

保存为 `document.py`。准备 `scan.pdf` 和 `question.wav`，后者使用 16 kHz、16 位、单声道 PCM WAV 的短录音。运行 `python document.py` 会发送两份文件和一段合成文字。这个程序只提取资料、朗读转写，不会把问句误当成基于文档的回答。

```python
import asyncio
import os
from pathlib import Path

from yawn_inference import Client, Provider, ocr, synthesize, transcribe


async def main():
    provider = Provider("deepseek", os.environ["DEEPSEEK_API_KEY"])
    async with Client(provider, timeout=180) as client:
        doc = await ocr(client, Path("scan.pdf"), purpose="rich_layout_recognition")
        for page in doc.pages:
            print(
                page.index + 1,
                {True: "已截断", False: "完整", None: "未知"}[page.truncated],
                page.text,
            )
        question = await transcribe(client, Path("question.wav"))
        print(question.text, question.usage)
        print("接下来的朗读由 AI 合成。")
        voice = await synthesize(client, question.text, format="wav")
        with Path("readback.wav").open("xb") as output:
            output.write(voice.data)


asyncio.run(main())
```

已有 `readback.wav` 时请先换一个输出文件名。OCR 页索引从 0 开始，展示时加一。文档问答可直接使用 `temporary_file` 和 `FileRef.part`，请求与文件身份相同。需要分析语气或背景声时用支持原生音频的模型。回答朗读要等待验证和业务提交，合成或投递失败时从持久化的最终文字继续。OpenAI Realtime 是模型朗读，逐字一致有要求时应另做核对。

## 知识检索和图像

运行[本地排序程序](../../examples/local_search.py)。一批请求把问题和三条文字发给 OpenAI，向量计算在远端，余弦排序在本地。会显示相似度、模型和维度。向量长度、嵌入模型或预处理不一致时不要比较。

```powershell
python examples/local_search.py "候鸟靠什么导航？"
```

反复检索大文件时，显式授权一个 `StoreRef` 或在 `temporary_store` 中工作。依次用 `add`、`wait`、`search`，恢复后通过 `status` 逐个核对仍允许访问的文件。`Knowledge.file_search` 把当前授权快照提供给模型。上一轮授权不自动扩大。若需要客户方逐次审批，只使用直接检索。

图像生成使用 `image`，将上一张 Artifact 放入 `inputs` 进行一次独立编辑。用 `on_preview` 观察预览，最终文件只保存成功返回的 `data`。在配套 Agent 仓库中，`examples/illustrate.py` 展示从授权文件、按需加载工具、引文复核到原图与编辑图的全流程。`examples/voice_document.py` 用同一会话回答扫描件问题，演示单独恢复朗读。

## 实时会话、视频和后台处理

先安装 `[realtime]` 扩展。录音用 24 kHz、单声道、16 位 PCM WAV，视频用可上传的短 MP4。请使用全新的私有目录。两个命令可以分别在不同的进程中运行。

```powershell
python examples/live_report.py .\report-01 start .\intro.wav .\clip.mp4 8.5
python examples/live_report.py .\report-01 resume
```

[程序](../../examples/live_report.py)在首个语音块到达时打断。默认未播放，报告 0 毫秒。Windows 下给第一条命令追加 `--play`，会同步播放首块中最多 50 毫秒，再按实际播放量截断。宿主可以替换 `frames` 和 `play_prefix`，持续向同一个会话送音并并发读取事件。

语音会话退出后另行上传视频，文件一小时过期。后台请求使用默认尽快完成窗口。`reference.txt` 先于提交落盘，`video.json` 保存任务回执。看到 ID 后请尽快运行 `resume`。每次最多等待 120 秒，超时可重试查询。报告存入 `reports.db`，仅展示目标前后 0.25 秒内确实取到的帧，否则说明证据缺失。重复消费同一结果只写一次。请保护并按自己的保留策略清理本地目录。

只需要即时问答时，用 `analyze_video`。本地媒体不想全量上传时提供 `LocalVideo.read`，只在批准的范围内回填实际帧和音频。回填的数据也会发送到服务端。没有授权时直接拒绝。

## 独立批任务

```powershell
python examples/batch.py .\batch-01
```

[批次示例](../../examples/batch.py)第一次运行保存 reference、上传两道独立问题并记录远端任务。再次执行相同命令会查询状态，完成后按原 ID 打印结果或错误。出现 `SubmissionUnknown` 且没有远端 ID 时请先对账。切勿删除目录后重新发送。`cancel` 返回时可能仍在取消中，需要重新查询确认。`retry_failed` 只允许原文和 ID 相同的明确可重试项，需先为新任务预留预算。

需要写入业务表时，参考[事务和外部交付边界](../architecture/lifecycle.md)。普通 Agent 并发、工具审批和官方 Batch 是不同操作。

## 切换绑定

从[按操作选择服务](providers.md)进入三个独立服务示例，或仅接入自有 OCR。已有 `Route` 继续可用，`provider.route(...)` 能复用端点和撤权策略。
