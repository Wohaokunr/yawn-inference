"""模型连接的创建、隔离和关闭。仅首次发起请求时加载传输 SDK。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable
from hashlib import sha256
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.parse import urlparse

logger = logging.getLogger(__name__)
T = TypeVar("T")

if TYPE_CHECKING:
    from openai import AsyncOpenAI


class ProviderUnavailableError(RuntimeError):
    """已配置提供商但当前安装没有对应的客户端。"""


async def _finish_close(closing: Awaitable[T]) -> T:
    """Join cleanup even under repeated task cancellation or an outer timeout."""
    from anyio import CancelScope

    task = asyncio.ensure_future(closing)
    cancelled = None
    try:
        with CancelScope(shield=True):
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError as exc:
                    cancelled = exc
        return task.result()
    finally:
        if cancelled:
            raise cancelled


def new_client(
    base_url: str, api_key: str, *, proxy: str | None, retry: bool
) -> AsyncOpenAI:
    try:
        from openai import AsyncOpenAI, DefaultAsyncHttpxClient
    except ModuleNotFoundError as exc:
        if exc.name != "openai":
            raise
        raise ProviderUnavailableError from exc

    options: dict[str, Any] = {}
    if proxy:
        if urlparse(base_url).scheme != "https":
            message = "使用代理池时提供商必须配置 HTTPS"
            raise ValueError(message)
        try:
            options["http_client"] = DefaultAsyncHttpxClient(
                proxy=proxy, trust_env=False, follow_redirects=False
            )
        except ValueError:
            message = "AI_PROXY_URL 格式不正确"
            raise ValueError(message) from None
    if not retry:
        options["max_retries"] = 0
    return AsyncOpenAI(api_key=api_key, base_url=base_url, **options)


class ClientPool:
    """One pool per client owner. Credentials are never used as readable keys."""

    def __init__(self) -> None:
        self._pool: dict[tuple[str, str, str, str, bool], AsyncOpenAI] = {}
        self.unsupported_choices: set[str] = set()

    def get(
        self,
        provider: str,
        base_url: str,
        api_key: str,
        *,
        proxy: str | None,
        retry: bool,
    ) -> AsyncOpenAI:
        # 密钥、代理认证和端点内可能带有的凭据不能直接出现在缓存键中。
        key = (
            provider,
            sha256(base_url.encode()).hexdigest(),
            sha256(api_key.encode()).hexdigest(),
            sha256((proxy or "").encode()).hexdigest(),
            retry,
        )
        if key not in self._pool:
            self._pool[key] = new_client(base_url, api_key, proxy=proxy, retry=retry)
        return self._pool[key]

    async def close(self) -> None:
        """关闭时先摘下本批连接，避免清掉等待期间创建的新连接。"""
        active = tuple(self._pool.values())
        self._pool.clear()
        self.unsupported_choices.clear()
        if not active:
            return
        results = await _finish_close(
            asyncio.gather(
                *(client.close() for client in active), return_exceptions=True
            )
        )
        if failed := sum(isinstance(item, BaseException) for item in results):
            logger.warning("有 %s 个模型连接未能正常关闭", failed)
