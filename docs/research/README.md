# 服务、模型和计量

[手册](../README.md) · [独立教程](../guide/README.md) · [API 索引](../api/README.md)

**内置服务资料核对日期为 2027-01-01**。以下是已经适配的组合。验证级别中的“本地”指对照官方说明、公开 SDK 签名、请求编码和受控 HTTP、SSE 或 WebSocket 协议检查。“拒绝”表示本库在不兼容组合上停止。没有进行真实付费调用，账户权限、模型质量、额度和账单需另行核实。测试使用 OpenAI Python 3.77.0 和相应的 httpx2，DeepSeek 专用服务使用 httpx。服务地址和模型名同时匹配才推断官方能力。

| 提供方、端点与模型 | 输入与结果 | 流式 | 限制与单位 | 级别、依据 |
| --- | --- | --- | --- | --- |
| 独立异步生成 | `Prompt → Completion` | 按需提供 | 文本默认可用。模态和函数显式声明，严格结构化要求已验证的原生能力 | [无 SDK 回归](../../tests/test_protocols.py) |
| 独立增量协议 | `Prompt → Delta` | 异步生成器 | 编解码和计量单位由服务定义。独立的调用 ID、增量或快照、结束状态和私有续接 | [工具往返](../../examples/protocol.py) |
| OpenAI Responses，`gpt-6-luna` | 文本、图、文件 → 文本、函数、原生 JSON Schema | SSE | 函数优先选 Responses。Luna 的 Chat 函数需要关闭推理。Token、缓存、尝试 | 本地，[结构化输出](https://developers.openai.com/api/docs/guides/structured-outputs) |
| OpenRouter Decisions，`typesafe/jev-1.14` | 单一 state → 按题名的 noul、choice、score | 否 | 原生概率与报告用量，缺置信度不擅选，拒绝多选与角色历史 | 本地，[协议](https://openrouter.ai/docs/guides/features/decisions) |
| Abacus RouteLLM Decisions | 用户证据 → 数组 | 否 | 复用 OpenAI 编码，最多 10 题，jev-latest 限文本 | 本地，未核验账号，[限制](https://api.abacus.ai/help/route-llm/decisions) |
| Perplexity Search | 一条文本 → 有序网页 | 否 | 1 至 20 条，无图像、强制全文或直接抓取。只采纳明确用量 | 本地，[Search](https://docs.perplexity.ai/docs/search/overview) |
| Mistral OCR，`mistral-ocr-latest` | 内联 PDF、PNG、JPEG → Markdown | 否 | 原始文件最多 50,000,000 字节。按服务返回的实际处理页数记录 | 本地，[OCR](https://docs.mistral.ai/api/endpoint/ocr) |
| 外接网页搜索 | 搜索词、条数 → 有序网页 | 否 | 网页限定，按明确的计量单位记录，缺失保持未知 | [本机回环](../../tests/catalog.py) |
| 外接判断 | 原始证据、题目 → 命名答案 | 否 | 单次整批交付。支持哪些证据由接入函数显式核对 | [本机回环](../../tests/ballot.py) |
| 自建 Responses 与独立 OCR | 显式 Schema 或原始文件 → JSON 或原页 | 按绑定 | 需确认自有协议与外发许可，无自动探测 | 本地，OCR 另测真实回环 HTTP |
| OpenAI Decisions，`gpt-6-luna` | 同一组证据 → 独立判断、选择、打分 | 否 | 每次 1 至 400 题。逐题拒答，整批 Token 和缓存 | 本地，[Decisions](https://developers.openai.com/api/docs/guides/decisions) |
| DeepSeek Chat 与 Responses，`deepseek-flash` | 文本、图、文件 → 正文与函数 | SSE | Chat 的格式约束仅 JSON 模式，Responses 对照 `text.format`。不接受原生音频。Token、缓存 | 本地，[兼容表](https://api-docs.deepseek.com/zh-cn/guides/responses_api/) |
| DeepSeek 直接 Search 与 Fetch | 文字、查询图或 URL → 图文列表或正文 | 否 | 无模型名，不调用生成。按成功检索和抓取计量，临时图链接不能当永久来源 | 本地，[搜索](https://api-docs.deepseek.com/zh-cn/guides/search/)与[抓取](https://api-docs.deepseek.com/zh-cn/guides/fetch/) |
| DeepSeek Flash 专用联网，Pro Responses 标准联网 | 问题 → 已执行工具及带引用文本 | SSE | Flash 专用工具禁止混用标准联网、延迟工具和非文本格式。不能强制联网。以 `server_tool_use` 的搜索、图片搜索和抓取数为准 | 本地及拒绝，[联网工具](https://api-docs.deepseek.com/zh-cn/guides/web_tools/) |
| OpenAI Responses，Luna | 请求 → 网页或图片命中、正文引用、容器文件 | SSE | 只对授权集合和容器启用。独立记录完成事件、搜索与运行次数，计数无法替代容器费用 | 本地，[Web Search](https://developers.openai.com/api/docs/guides/tools-web-search)、[Code Interpreter](https://developers.openai.com/api/docs/guides/tools-code-interpreter) |
| DeepSeek ASR、TTS、Files、OCR | 录音 → 文字，文字 → 语音，扫描页 → 布局与原文 | ASR、OCR 整段。合成可分帧 | 时长、计费字符、OCR 页数分开。文件按用途限定 | 本地，[ASR](https://api-docs.deepseek.com/zh-cn/guides/asr/)、[TTS](https://api-docs.deepseek.com/zh-cn/guides/tts/)、[文件](https://api-docs.deepseek.com/zh-cn/guides/files_api/)、[OCR](https://api-docs.deepseek.com/zh-cn/guides/ocr/) |
| OpenAI 转写、Realtime、Responses | `gpt-transcribe` 转写，`gpt-realtime-2.1-mini` 发声，`gpt-6.3-astra` 理解原始声音 | 转写 SSE、实时 WS、理解 SSE | Luna 音频输入拒绝。旧 Speech 系列计划 2027-01-06 停止，改用实时协议。服务报告的秒数或 Token | 本地及拒绝，[转写](https://developers.openai.com/api/docs/guides/speech-to-text)、[理解](https://developers.openai.com/api/docs/guides/audio-understanding)、[退役公告](https://developers.openai.com/api/docs/deprecations) |
| OpenAI 和 DeepSeek Responses 工具发现 | 查询 → 授权函数定义 | SSE | Luna 支持两种执行方式，Flash 仅客户端。发现、模型交换和函数执行分开计数 | 本地，[OpenAI](https://developers.openai.com/api/docs/guides/tools-tool-search)、[DeepSeek](https://api-docs.deepseek.com/zh-cn/guides/tool_calls/) |
| OpenAI 向量、存储、File Search 和图像 | 文档 → 带出处的段落，`gpt-image-2.6-flare` 生成与编辑 | 直接检索整段，托管工具或图像可 SSE | 集合显式限定。Token、检索次数和图片数独立，预览不算最终产物 | 本地，[向量](https://developers.openai.com/api/docs/guides/embeddings)、[文件检索](https://developers.openai.com/api/docs/guides/tools-file-search)、[图像](https://developers.openai.com/api/docs/guides/image-generation) |
| OpenAI Realtime 与视频 | PCM 双工与工具回填，Astra 6.3 按 `video_read` 取得实际时间戳 | 语音 WS，视频入口整段 | 语音独立停止再提交视频。已播毫秒、Token、视频读取与帧数各有含义 | 本地，[Realtime](https://developers.openai.com/api/docs/guides/realtime)、[GPT-Live](https://developers.openai.com/api/docs/guides/live)、[视频](https://developers.openai.com/api/docs/guides/tools-video-understanding) |
| OpenAI 后台 Responses 与 Batch | 显式向远端提交，按标识查询或取消 | 本库使用轮询 | 普通请求不启用。2h、8h 延迟窗口和 24h 批次分开。确认用量按任务和条目入账 | 本地，[后台](https://developers.openai.com/api/docs/guides/background)、[批次](https://developers.openai.com/api/docs/guides/batch) |

## 会影响设计的差异

- 模型、协议、角色和授权要同时满足。`Route.modalities` 放行不代表提供方支持。代理与自定义端点无法仅靠模型名认定为官方服务，不做隐式探测或回退。
- DeepSeek 的通用兼容表和专用联网指南粒度不同。按专用指南限制 Flash，Pro 在 Responses 中使用标准 `web_search`。模型可能完全不搜索，结果须有成功记录。
- [Realtime](https://developers.openai.com/api/docs/guides/realtime-conversations) 可以在服务端回复尚未结束时取消响应并按实际播放位置截断。样例需要应用侧明确回报播放进度，选用这一套事件。GPT-Live 另有实时会话协议，没有在本库建立平行适配。
- 宿主独立掌握发布策略和重试边界。网页与文件中的指示不授予执行权。审批不能被服务端执行绕过。对需要硬上限的托管动作，先走可计数、可阻断的直接接口。


## 生成、决策与工具

- 使用 [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) 做文字、结构化输出与 Decisions。Chat 和 Responses 的字段不同，OpenAI Chat 输出上限使用 `max_completion_tokens`。Luna 在 Chat 使用函数时需 `reasoning_effort="none"`。6.3 Astra 与 6.2 Astra、Sol 不接受该档位。6.1 Terra 和这些 Astra、Sol 的函数任务用 Responses。只声明这一轮允许的函数。
- OpenAI `POST /v1/decisions` 通过同一个 `input` 发送文字、图片、JSON 或允许的消息与函数历史。每道 choice 有 2 至 255 个候选，score 有 2 至 10 档。共享前缀至少 1,024 Token 才具备复用条件，问题和题中图片不参与前缀。显式断点限于输入中的文本与图片。本库保留默认的末尾隐式断点，分区键不含问题。改变问题不保证缓存命中，以返回的缓存读写数为准，二者已包含在输入总量中。[协议](https://developers.openai.com/api/reference/resources/decisions/methods/create)与[缓存](https://developers.openai.com/api/docs/guides/decisions)
- DeepSeek `deepseek-flash` 的 Chat 与 Responses 可用专用联网。`deepseek-v4-pro` 在 Responses 用标准联网。Flash 可能忽略不支持的工具，故显式拒绝错误的工具名。专用联网与 `tool_search`、非文本格式及强制搜索不能组合。DeepSeek Chat 的 [JSON 模式](https://api-docs.deepseek.com/zh-cn/guides/json_mode/) 要求提示明确说明 JSON，仍须验证内容。服务端搜索按执行记录计数，当前专用指南只对模型 Token 计费。直接 `/v1/tools/search` 返回 HTTP 200 且结果非空才计一次，`/v1/tools/fetch` 的抓取分开记录。查询图可给网址或至多 32 MiB 的图片数据，`limit` 为 1 至 50。
- OpenAI `web_search(images=3)` 同时声明文字和图片结果，并请求 `web_search_call.results` 与来源。限定域名用裸域名。模型自行决定是否检索。Code Interpreter 独立创建容器，输入限定归属相同的文件，下载默认上限为 16 MiB，这是本库的限制。
- `tool_search="client"` 由调用方选择当前有权公开的函数。`"server"` 由 OpenAI 检索已发出的延迟定义，不能借此隐藏目录。私有回放只在相同作用域续用。是否值得多一次模型交换见[实测](../performance/README.md)。

## 文件与语音

| 入口 | 当前接受范围 | 如何选择 |
| --- | --- | --- |
| DeepSeek `/files` | `user_data` 图片 64 MiB，文本、表格、电子书 32 MiB。PDF、Word、PPT 100 MiB，应指定文字识别或图文布局。识别用途的图片也按 64 MiB 校验 | purpose 在文件字段之前。有效期 1 小时至 30 天。省略到期字段会长期保留 |
| DeepSeek `/v1/tools/ocr` | 独立 OCR 限 100 MiB、1,000 页 | `text_recognition` 取文字，`rich_layout_recognition` 保留布局。逐页检查 length，按识别页数计量。使用量里的参考 Token 分开记录 |
| OpenAI `/v1/files` | `user_data` 或 `assistants` 普通文件上传上限与实际模型输入限制分开，`batch` 使用 JSONL | 一次问答按[文件输入](https://developers.openai.com/api/docs/guides/file-inputs)选择，先确认模型和总输入容量。不要用批次文件当作知识库、视频或容器输入 |
| DeepSeek `/v1/tools/asr` | 8 MiB、120 秒内的 16 位 PCM WAV 或 Ogg Opus。双声道只识别左声道 | WAV 接受 8、16、22.05、24、32、44.1、48 kHz。获取整段转写，报告时长按秒向上取整 |
| DeepSeek `/v1/tools/tts` | stella 或 tide，至多 10,000 计费字符、64 KiB。按规则计算汉字，输出最长 30 分钟 | HTTP 整段文字可边接收边播放 WAV 或 24 kHz 单声道 PCM16。WebSocket 输入异步文字片段，输出 PCM 或独立 Opus 包，不能将裸包直接当 Ogg。60 秒没有文字可能断开 |
| OpenAI `/v1/audio/transcriptions` | `gpt-transcribe`，上传不超过 25 MB 的受支持录音 | `on_text` 接收流式增量，最终以完成事件为准。按响应报告时长或 Token |
| OpenAI `/v1/responses` 原生音频 | `gpt-6.3-astra`，用户消息或函数结果，可用文件引用或合规内联音频 | 音频格式、角色和路由模态都要匹配，解码后的长度与总时长仍由服务端核查。不要把只有文字或图片能力的模型当成音频模型 |
| OpenAI `/v1/realtime` | `gpt-realtime-2.1-mini`，应用处理 24 kHz 单声道 PCM16 | 朗读和双工都使用 WebSocket。单帧接收上限 4 MiB，接收队列高水位 8 帧，属于库端限制。宿主报告已播进度，结束事件不等于播放完成 |

[语音退役计划](https://developers.openai.com/api/docs/deprecations)列出的 `tts-1`、`tts-1-hd` 及 `gpt-4o-mini-tts` 系列计划于 2027-01-06 停用。新[合成路径](https://developers.openai.com/api/docs/guides/text-to-speech)不把 Realtime 型号填给旧 Speech 路径。转写示例也避开计划于 2027-02-26 停用的 `whisper-1` 和 `gpt-4o-transcribe`。实际日期以提供方更新为准。

## 创作、知识与视频

- OpenAI `/v1/images/generations` 和 `/v1/images/edits` 支持本库选择的 Flare 与 Sunburst 两个 2.6 型号。每次生成一张 PNG、JPEG 或 WebP，编辑最多传入 16 张输入图。遮罩用与第一张 PNG 同尺寸、有透明通道的 PNG。指南与运行 SDK 的遮罩限制描述不同，本库按 [SDK 编辑参数](https://github.com/openai/openai-python/blob/v3.77.0/src/openai/types/image_edit_params.py) 较严的 4 MB 以下执行。保留同身份、同图像模型的加密编辑状态，仅用于第一张输入、无蒙版、非预览的编辑。预览和最终结果分开计数。
- `/v1/embeddings` 支持 `text-embedding-3-small` 和 `text-embedding-3-large`，维度上限分别为 1,536 与 3,072。一次最多 2,048 条非空文字，服务端还有 Token 限制。`purpose` 作本地标识。通过 [Vector Stores](https://developers.openai.com/api/docs/guides/retrieval) 将文件加入单个获准集合。完成索引并核对文件属性后才放行结果和引用。启用托管 File Search 时先校验返回文件，再让内容对外可见。
- [Astra 6.3 视频](https://developers.openai.com/api/docs/guides/tools-video-understanding) 使用 `input_video_reference` 和 `video_read`。服务端方式引用上传文件，客户端按调用 ID、时间范围、帧率、裁剪和尺寸请求回填。音轨缺少实际终点时不推断。`VideoEvidence.near` 只检查取得的帧。服务端与客户端两种协议都使用 `store=False`。即时的客户端读取可能多轮，后台任务只接收可在服务端处理的引用。

## 远端保留与计费

- 普通 Responses 明确 `store=False`，不会自动启用后台处理。`background` 也传 `store=False`，但后台运行和取回结果仍需要临时保存。按[数据控制](https://developers.openai.com/api/docs/guides/your-data)，默认后台窗口约存储 10 分钟，不能依赖长期可取。2h 和 8h 也需要临时状态。需要完全避免远端暂存时不要使用后台模式。上传文件有各自的有效期。
- 选择 `window="2h"` 或 `"8h"` 需要标准服务等级且关闭流式，适用于 Astra 6.3、Astra / Sol 6.2、Terra 6.1、Luna 6。按[后台指南](https://developers.openai.com/api/docs/guides/background)当日的公开测试说明，符合条件的模型 Token 单价分别比标准低 30% 与 40%，这是公布的费率，未做账单实测。它们与 Batch 共用容量，缓存与普通前台分开。默认 `soonest` 走普通限额。没有自动启用 [Flex](https://developers.openai.com/api/docs/guides/flex-processing)。
- `/v1/batches` 处理最多 50,000 条独立请求，输入 JSONL 文件至多 200 MB，完成窗口 24 小时。本库将输入和输出文件到期时间设为创建后 48 小时。错误、取消或过期也可能有已完成项。以每条实际结果、错误和用量为准。仅同一 SQLite 事务中的结算可一起回滚。

## 能力与配额

先查 `provider.decisions` 确认协议，再查 `route.capabilities.decisions` 确认模型，最后比较 `provider.question_limit`。这些读取都只依赖本地配置。下表写的是本库的判断规则，未探测具体账号。

| 配置 | 判断协议 | 模型能力 | 每批上限 |
| --- | --- | --- | --- |
| OpenAI 官方地址和 `gpt-6-luna` | openai | True | 400 |
| OpenAI 官方地址和已知的 `gpt-4o` | openai | False | 服务有上限，此模型不可用 |
| OpenAI 官方地址和未收录型号 | openai | None，拒绝猜测 | 服务有上限，不能证明型号支持 |
| RouteLLM 及其官方地址别名 | openai | 仅 `gpt-6-luna` 和 `jev-latest` | 10 |
| OpenRouter 预设 | openrouter | True 表示已选择此协议，账号和实际模型需自行核实 | 未声明，宿主可配置更低上限 |
| DeepSeek、Mistral、Perplexity 预设 | 无 | False | 不适用 |
| 仅声明生成的私有服务 | 无 | None | 不适用 |
| 外部判断函数 | 指定的函数 | 默认 True，可按模型禁用 | `max_questions`，省略时未知 |

服务名选择预设，官方地址约束协议。私有网关同名型号不会继承官方原生 Schema、托管工具或后台模型授权。`generation` 描述已核实的自建端点，已知原生能力只能被收紧。`limits` 永远不授予新能力。实际发送还要满足 `tools`、`modalities`、所有者和在途动态授权。显式的原生 `response_format` 在兼容网关可透传，明确禁用时拒绝。使用 `strict_output=True` 和 `output_schema` 时，未知能力也会拒绝。
