# 升级到 0.1.17rc4

[手册](../README.md) · [变更日志](../../CHANGELOG.md) · [兼容性](../research/README.md)

## 独立安装

基础包要求 Python 3.10 至 3.x、`httpx>=0.28,<1` 和 `anyio>=4`。仅 Python 3.10 额外安装 `async-timeout>=5,<6` 来提供和新标准库相同的超时上下文。普通异常分类和独立协议不要求厂商 SDK。

| 使用范围 | 命令 |
| --- | --- |
| 本地函数、外部协议、直接 HTTP 的检索与 OCR | `python -m pip install "yawn-inference==0.1.17rc4"` |
| 内置模型生成、判断，以及需要 OpenAI SDK 的服务 | `python -m pip install "yawn-inference[openai]==0.1.17rc4"` |
| 上述能力和实时声音、异步分段合成 | `python -m pip install "yawn-inference[realtime]==0.1.17rc4"` |

从 GitHub Release 下载的话，在 wheel 所在目录先对照 `SHA256SUMS`。以下安装内置生成能力，纯基础环境去掉 `[openai]`。

```powershell
python -m venv .inference-rc4
$py = ".\.inference-rc4\Scripts\python.exe"
$whl = ".\yawn_inference-0.1.17rc4-py3-none-any.whl"
Get-FileHash -Algorithm SHA256 -LiteralPath $whl
& $py -m pip install "$whl[openai]"
& $py -m pip check
& $py -I -c "import yawn_inference as y; print(y.__file__)"
```

`[openai]` 安装 `openai>=3.74.1,<4`，SDK 自行解析它的 HTTP 依赖。`[realtime]` 包含 SDK 与 `websockets>=15,<18`。配套 Agent 的旧推理扩展仍带 SDK。

```powershell
$agent = ".\yawn_agent-0.7.0rc14-py3-none-any.whl"
& $py -m pip install "$agent[inference]" "$whl[realtime]"
& $py -m pip check
```

## 从 rc3 切换

- 以前只装基础包就能用生成 SDK。升级部署配置时显式选择上面的扩展并重新生成自己的锁文件。库不会自动安装扩展。
- `Route(model, url, key)`、`Provider("openai", key)`、`complete`、`Client`、借入 `Endpoint`、字典版 `Request` 与 `assistant_payload` 都还可用。内置路由默认仍是 Chat。已有 v2 等价绑定可以继续恢复。更早快照按下方说明核验。
- 新的本地函数或自有服务使用[直接绑定](../guide/protocols.md)。普通业务只换 Route。外部协议绑定须使用稳定名称，并在协议语义变化时更新名称。
- 旧 `Transport.complete(route, request, timeout)` 仍收字典。它只接管唯一或默认旧路由。多路由且无 `default` 时须明确指定默认项，其他路由按各自绑定执行。需要流式时迁至 `Provider(stream=...)`。不能重放的请求指定 `retryable=False`。
- 函数调用参数必须是完整 JSON 对象。旧无参数的原生空串继续按兼容规则处理。流只有正常结束且通过校验后才交付终态，按 `Completion.calls` 执行。`VoiceTool` 保留为 `Tool` 的别名。

## 从 rc2 切换

1. 保留单次 `complete(route, text)`。长期运行使用 `async with Client(route) as client`。已有命名表和借来的 Endpoint 仍可用。`Client(provider)` 单独调用专用操作时不用模型，生成时必须指定 `route=`。同一服务的连接由 Client 持有，停止接单并等待任务结束后再关闭。
2. `route.capabilities.decisions` 是模型判断能力，`provider.question_limit` 是单批容量。未声明协议的私有网关请先按实际接口指定 `decisions`。宿主的 `max_questions` 只能收紧。超限、缺能力及撤权均不会自动切换到生成。
3. 从 `Provider.route` 选择模型和限制。配置上的地址、密钥、代理沿用原服务。换凭据时用 `dataclasses.replace(service, key=new_key)` 产生新服务。旧式独立 Route 仍支持 `replace(route, key=...)`。SDK 和直接 HTTP 均不隐式继承环境代理或跟随重定向，需要代理时请显式传入。
4. 新的 v2 恢复摘要包含有效模型限制、工具和模态许可。默认桥接和同一 Route 可以互换。旧摘要无法证明这些条件，配套 Agent 提供 `examples/migrate_rc12.py` 受信档案迁移示例。保留原始记录，禁止直接写入当前模型摘要。
5. [外接函数](../guide/providers.md#只接一个操作)按操作接入。显式传入的输出额度、严格格式和工具许可同样约束自定义 Transport。冲突的 `extra_body` 在发送前报错。

## 从 rc1 切换

- 旧 Route 和借入 Endpoint 保持原用法。切换协议用 [Provider.route 和独立服务](../guide/providers.md)。能力读取 `route.capabilities`。按名 Decisions 不接收旧 Endpoint 数组，改从 `decide` 传 Question。RouteLLM 超过十题在本地拒绝，宿主必须选择容量足够的服务。
- 文档 ID、purpose、结束原因可能为 None。页号使用 `page.index`，按 `page.format` 选择纯文本或 Markdown 渲染。`page.truncated is False` 才允许显示“完整”。旧写法 `if not page.truncated` 无法区分未知。
- 新上传文件和知识库引用自动带 identity。手写的旧无绑定引用只兼容原官方端点和获准 owner。受信宿主独立查实原归属后，按 `FileRef(file_id, "openai", owner, identity=original.identity)` 建立绑定。不向另一个网关重放 ID。
- 新 RemoteJob 记录版本为 2。版本 1 缺少指纹，只能在宿主核验原官方 OpenAI 配置后使用 `RemoteJob.load(record, owner=owner, output_budget=budget, original=original)`。重新查询远端状态，再保存新版记录，沿用原消费回执。所有记录仍须存放在受控位置。

## 从更早候选升级时一并检查

1. 现有 `Route`、`complete`、`Client`、借用的 `Endpoint` 和 `collect_stream` 仍可用。能力识别请传入真实协议。`model_capabilities(url, model, responses=True)` 用于 Responses。OpenAI Chat 的输出上限改用 `max_completion_tokens`。无权访问的模态、托管工具与冲突的 `extra_body` 在发送前拒绝。
2. `Endpoint.decide` 的整批旧语义保留。移除原先只供内部调用的 `openai.decision_values`，需要保守映射时使用 `Decision.values()`。需要部分成功、拒答和置信度时用 `decide` 或 `Client.decide`。`Completion.parts` 为有序原始内容。迭代 `calls` 只处理本地函数。函数发现使用 `lookup` 和 `supply_tools`。既有纯文字使用者继续读 `text`。
3. 业务代码用 `Provider` 和专用函数。需要保持连接时用 `async with Client(provider)`，不要混用不同身份。将借入 ID 建成 `FileRef`。只删除自己拥有的上传。文件、容器和向量库的保留期限不同。
4. 先检查 `outcome` 与证据，再发布正文或产物。音频和图片预览不能当成最终结果。朗读前提示为 AI 合成。保存已提交文字，播放失败不重新运行任务。
5. 后台提交前先预存唯一标识。恢复从受保护的 `RemoteJob.dumps()` 记录和新的授权上下文开始。确认远端状态和 SQLite 回执后再决定是否重试。短时存储和批次文件都需要获准。

## 现有业务项目

以下均为建议，未更改或部署业务项目。详细路径和回归顺序见配套 Agent 仓库 `docs/releases/migration-rc13.md`。

| 项目与真实文件 | 接入位置 | 建议回归顺序 |
| --- | --- | --- |
| YawnBot `deploy/ai/requirements.txt`、`src/bootstrap/features.py`、`src/integrations/inference/llm.py` | 隔离环境装配套候选，撤下旧适配包依赖时同步重建部署哈希，改用 `yawn_agent.integrations.inference`。保留 `_Exchange.run`、`generation_request` 的队列、观察和预算 | 普通文本、借入客户端、换路由、撤权、断流、用量缺报 |
| YawnBot `src/integrations/agent/tools/planner.py`、`group/proactive.py` | `_questions`、`_decision_plan` 与 `src/integrations/agent/prompts/defaults/planning.py` 的 SEGMENTS 一起核对。2 道基础题加 14 段及 1 至 16 个工具包，共 17 至 32 题。保留原阈值与授权，`_generate_proactive_reply` 仍决定是否发言 | 近似平票、拒答与无权工具，等待时无生成 |
| YawnBot `src/yawn_infrastructure/web_search/client.py`、`src/yawn_application/web_search.py`、`src/integrations/agent/runtime/deepseek_turn.py` | 复用 `search`、`fetch`、`ocr`、`transcribe` 和 `synthesize`。保留 `WebSession.reserve`、`metered`、`_request`、附件隔离和平台交付 | 来源、配额、跨用户、临时文件清理、语音失败只重试交付 |
| yawn_test `pyproject.toml`、`main.py`、`lessons/lesson_model.py`、`team_demo.py` | 现有 `Route` 调用保留。`run_lesson` 所在模块从配套 Agent 导入 `InferenceModel`。`build_team` 继续使用限定成员 | 先跑两轮会话，再按 `01_session.py`、`02_tool.py`、`03_basket.py` 核对调用和写入，最后验证成员隔离 |

升级前保留旧记录副本和旧环境。在隔离环境确认旧文件引用、审批和模拟恢复后再切换写入方。不要让两个版本同时消费同一个待办。
