# 后台与批次

[公开 API](README.md) · [协议和生命周期](../architecture/lifecycle.md)

## background

显式选择远端后台处理。Window 可取 `soonest`、`2h` 或 `8h`。传入带有效期的远端视频前应保证窗口覆盖。`reference` 可在发送前生成并持久化。

```text
async background(
    provider: Provider | Client,
    text: str,
    *,
    model: str = 'gpt-6.3-astra',
    video: FileRef | None = None,
    window: Window = 'soonest',
    max_output_tokens: int = 2048,
    reference: str | None = None
) -> RemoteJob
```

## submit_batch

将相互独立的文本请求提交成 OpenAI 24 小时批次。任务依赖必须由应用另行排序。

```text
async submit_batch(
    provider: Provider | Client,
    items: Sequence[BatchItem],
    *,
    model: str = 'gpt-6-luna',
    max_output_tokens: int = 1024,
    reference: str | None = None
) -> RemoteJob
```

## BatchItem

`id` 对应协议的 custom_id，在一个批次内唯一。不要在此放敏感信息。

```text
BatchItem(id: str, text: str)
```

## RemoteJob

不可变句柄。`id` 是远端 ID，`reference` 用于对账。用返回的新句柄更新状态。`batch` 区分批次，`terminal` 判断终态。单项读 `result`，批次读 `items`。从可信记录恢复时重查归属、端点身份、总输出预算和远端状态。版本 1 需要 original，见[迁移](../releases/README.md#从-rc1-切换)。`consume` 在同一 SQLite 事务中写入消费回执、用量及业务结果。

```text
RemoteJob.dumps() -> str
RemoteJob.load(
    record: str,
    *,
    owner: str,
    output_budget: int,
    original: Provider | None = None
) -> RemoteJob
async RemoteJob.poll(provider: Provider | Client) -> RemoteJob
async RemoteJob.wait(provider: Provider | Client, *, timeout: float = 300) -> RemoteJob
async RemoteJob.cancel(provider: Provider | Client) -> RemoteJob
async RemoteJob.retry_failed(
    provider: Provider | Client,
    items: Sequence[BatchItem]
) -> RemoteJob
async RemoteJob.consume(
    provider: Provider | Client,
    db: Connection,
    apply: Callable[[Connection, JobItem], None]
) -> tuple[str, ...]
```

## JobItem

按提交 ID 对应成功结果或错误。只有 `retryable` 的确认失败项可通过 `retry_failed` 原样重提。

```text
JobItem(id: str, result: Completion | None = None, error: str = '')
```

## SubmissionUnknown

提交结果不明。有远端 ID 时用 `job` 查询，无 ID 时 `job` 为 None，按 `reference` 和可选的 `input_file_id` 对账。不要重发。

```text
SubmissionUnknown(job: RemoteJob)
```

## WaitTimeout

仅表示本地等待用尽。可以通过 `job` 继续查询或显式请求取消。

```text
WaitTimeout(job: RemoteJob)
```
