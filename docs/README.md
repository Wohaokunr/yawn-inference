# YawnInference 使用手册

Python 3.10 及以上。当前候选版本为 **0.1.17rc4**。只用一个服务时，从它对应的函数开始。

| 想做的事 | 去哪里看 |
| --- | --- |
| 安装与首次对话 | [快速开始](../README.md) · [独立运行的教程](guide/README.md) |
| 只接一个生成函数或新协议 | [接入指南](guide/protocols.md) · [可运行的工具往返](../examples/protocol.py) |
| 更换模型、判断、检索、OCR | [独立绑定、网关与扩展示例](guide/providers.md) |
| 查看签名或返回类型 | [公开 API](api/README.md) · [有序内容与决策](api/content.md) · [检索和创作](api/research.md) · [文件、语音与视频](api/media.md) · [远端任务](api/jobs.md) |
| 确认请求是否允许 | [端点、模型、限制和核对依据](research/README.md) |
| 复用连接、交付结果、恢复任务 | [请求和资源生命周期](architecture/lifecycle.md) · [高级适配](api/advanced.md) |
| 评估开销 | [本地性能对照](performance/README.md) |
| 从旧发行版切换 | [升级与宿主迁移](releases/README.md) · [变更日志](../CHANGELOG.md) |

核心包没有 Agent 依赖。需要业务会话、审批或多成员协作时可以在独立环境安装配套的 `yawn-agent[inference]`，本地安装时同时传入两个 wheel。
