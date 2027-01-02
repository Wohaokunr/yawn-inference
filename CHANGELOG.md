# Changelog

## 0.1.17rc4

- 基础安装移除厂商 SDK。内置模型生成和判断安装 `[openai]`，实时声音安装 `[realtime]`。Python 3.10 使用超时回移包。详见[升级说明](docs/releases/README.md)。
- `Provider` 可直接绑定单次生成和流式异步函数。`Turn`、`Media`、`Tool` 表达输入，函数接收 `Prompt`。支持进程内计算、借用外部资源、受管 HTTP 和自定义认证头。见[协议接入](docs/guide/protocols.md)。
- 新旧路由共用授权、总时限、重试预算与用量保护。`Completion.turn()` 回填工具与续接，`Delta.incremental` 区分新增与快照。交错调用在流正常结束后校验。含副作用的自有操作请显式设置 `retryable=False`。
- 保留内置 Chat、Responses、DeepSeek 的参数处理和原生重放，保留单次 `Transport`、借用 SDK 和专用服务。多路由下旧传输仅作用于默认项。`VoiceTool` 为 `Tool` 的别名。

## 0.1.17rc3 · 本地候选

- 一份 Route 可直接建立长期 Client，复用生成、流、判断和专用服务连接。保留原命名表、借用 SDK 和短入口。客户端并发关闭两类连接。流式授权复核遇到取消时保留已接收的计量。
- 服务能力、模型限制与单批配额分别判断。修正无判断服务显示 400 题及别名绕过限额的问题。
- 第三方可只接网页搜索或批量判断。配置的文本表示隐藏搜索、判断及 OCR 回调中的私有参数。复用原有结果、授权和计量，不要求独立适配包。
- 恢复身份包含有效授权及原生协议。升级前阅读[迁移说明](docs/releases/README.md)。

## 0.1.17rc2 · 本地候选

- 服务配置可直接绑定模型。保留 Route、借用 Endpoint、旧 Decisions 和单方法 Transport。
- 新增 OpenRouter 命名判断、RouteLLM 约束、Perplexity 网页检索、Mistral OCR 和单函数 OCR 扩展。没有新增必装依赖。
- 文件、知识库、托管工具和后台任务核对端点身份。OCR 页码取原文档位置，完整性未知时返回 None。见[迁移说明](docs/releases/README.md)。

## 0.1.17rc1 · 本地候选 · 2027-01-01

- 原有 `Route`、`complete`、`Client`、`Endpoint` 和流式收集合并保留。补充按模型与协议选择的原生输出约束、独立 Decisions、图文检索、引用及托管工具。
- `Provider` 提供无虚构模型名的专用入口。文件、OCR、转写、语音、图像、向量检索和视频能借用长寿命 Client。文件归属与删除权分开。
- 可选 `[realtime]` 供 WebSocket 合成和双向语音使用。后台和 Batch 任务显式提交、恢复和结算。默认对话不创建远端任务。
- 托管动作在响应丢失后不自动重发。扩展参数不得改写授权字段或输出限额，部分旧组合在发送前拒绝。见[升级说明](docs/releases/README.md)、[能力表](docs/research/README.md)及[本地测量](docs/performance/README.md)。

## [0.1.16rc1](https://github.com/Wohaokunr/yawn-inference/releases/tag/v0.1.16rc1) · 预发布版

- 新增 `await complete(route, text_or_request)`，沿用现有 Client、重试、计量与关闭路径。
- 限制单个 Endpoint 的并发交换，保留调用者拥有的 SDK。拒绝未声明的工具和会覆盖授权、预算或协议控制的扩展字段。
- 保留 Responses 的提供方扩展，明确诊断未生效的采样、思考和工具选项。Responses 不接受音频输入，Chat 保留原有格式。
- Responses 流收到完成事件后继续读到 SDK 正常结束，使 HTTP/1.1 连接可以归还连接池。拒绝终态后的额外内容，超时和提前退出仍会关闭流。
- [在线示例](examples/complete.py)取代旧的 Echo 演示，自动测试继续使用本地传输。

## [0.1.15](https://github.com/Wohaokunr/yawn-inference/releases/tag/v0.1.15)

- Preserve exact earlier charges when authorization fails before the next transport attempt. A local timeout no longer triggers transport retries or erases known input and output counters.

## 0.1.14

- Keep the known subtotal in `reported_tokens` when retries lack a complete total. This also applies to stream collection, classified failures and `combine_usage`.
- Reject conflicting output limits in `extra_body` during protocol encoding and disable uncounted SDK retries for observed requests.
- Wait for both stream and pool cleanup under repeated cancellation. Shutdown can take as long as the underlying close operations.

## 0.1.13 — local candidate

Add keyword-only Request.token_budget and input_reserve. Before repeating an unpublished request, deduct known charges and reserve the prompt again. Stop on missing usage or an exhausted offer. Keep the original charge when authorization expires before a retry. Suppress nested SDK retries and implicit tool-choice fallback under a token cap.

## 0.1.12 — local candidate

Align streaming retries with completion accounting. Request totals include only counters reported on every attempt. Client totals retain every reported charge, including failed attempts, without counting repeated snapshots twice. An attempt with unknown usage can now make a retried stream ineligible for a token-capped agent run.

## 0.1.11 — local candidate

Expose Request.on_attempt at the authorized custom transport and SDK entry points, including explicit retries and tool choice fallbacks. Keep usage counters independent of attempt counts.

## 0.1.10 — local candidate

- Read trailing usage before rejecting a DeepSeek stream for interrupted generation or invalid structured output. Once a usage event has been published, the client will not restart the stream.
- Expose request-scoped counts on `InferenceError.usage`. Non-streaming retries return only counts known across all attempts, including when the final attempt fails. Client counters retain all reported charges.
- Use `combine_usage` to apply the same accounting to application-managed retries and fallbacks.

## 0.1.9 — local candidate

- Keep request guards in the caller's task through retries and stream reads. Check forced tool names after provider fallback and account for trailing usage on rejected streams.
- Respect the caller's exact output limit. Include reported costs of billed retries in the completion and preserve unknown counters.
- Reconcile Responses previews with terminal text before releasing calls. Drop interrupted calls and discard private continuations after changes to public text, arguments or call order.

## 0.1.8 — local candidate

- Share request capacity with a caller-owned `RequestQueue`. Both priorities consume the same timeout while waiting and release slots on cancellation.
- Decode Responses terminal events and non-streaming completions through one path. Preserve final text alongside tool calls and distinguish output limits from refusals.
- Stop retries after client closure. Reject unsolicited calls from custom transports while retaining reported usage.
- Removed `Endpoint.chat_message()`, `openai.response_message()` and the direct Pydantic dependency. Read `Completion` fields and replay with `assistant_payload` instead.

## 0.1.7 — local candidate

Run decisions, completions and streaming through the same guarded endpoint. Decode Responses directly to Completion. Reject disabled or malformed calls, account for usage before stream rejection and scope tool-choice fallback to a connection, model and protocol.

## 0.1.6 — local candidate

Use image references for Responses, constrain reasoning replay to supported fields and reject calls when tools are disabled.

## 0.1.5 — local candidate

Check request access on each dispatch, including retries and streaming fallback. Disable implicit retries for guarded borrowed SDK clients.

## 0.1.4 — local candidate

Scope Flash/Pro capabilities and private continuations to the selected Chat or Responses endpoint. Normalize thinking and forced calls, file blocks and JSON output. Recover interleaved streams, detect missing finish events, honor retry hints and measure first visible text. Report safety and reasoning token subsets separately.

## 0.1.3 — local candidate

Share protocol encoding, completion validation and stream cleanup between Client and borrowed endpoints. Preserve usage on rejected batches. Add bounded tool-choice fallback, dispatch checks, Decisions requests and protocol probes.

## 0.1.2 — local candidate

Retry transient stream failures only before the first event, using one deadline. Request chat usage even without an output cap and account for cumulative usage once. Share call validation across streamed and complete responses. Export protocol fallback rules and Decisions answer validation for hosts.

## 0.1.1 — local candidate

Preserve final-only Responses text, reject unindexed stream fragments, and suppress tool calls on refusal. Request usage for budgeted chat streams and derive a total only when both input and output counts are known.

## 0.1.0 — local candidate

Initial extraction. Asynchronous model routing, streaming and provider transports.
