"""模型连接的创建、隔离和关闭。仅首次发起请求时加载传输 SDK。"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Awaitable
from hashlib import sha256
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.parse import urlparse

from .errors import InferenceError

logger = logging.getLogger(__name__)
T = TypeVar("T")

if TYPE_CHECKING:
    import httpx
    from openai import AsyncOpenAI

    from .deepseek import DeepSeekClient
    from .provider import Provider


class ProviderUnavailableError(InferenceError, RuntimeError):
    """已配置提供商但当前安装没有对应的客户端。"""


def transport_error(exc: BaseException) -> str | None:
    """Classify only transports already used by the process."""
    if "httpx" in sys.modules:
        import httpx

        if isinstance(exc, httpx.TimeoutException):
            return "timeout"
        if isinstance(exc, httpx.TransportError):
            return "connection"
    if "openai" in sys.modules:
        from openai import APIConnectionError, APITimeoutError

        if isinstance(exc, APITimeoutError):
            return "timeout"
        if isinstance(exc, APIConnectionError):
            return "connection"
    return None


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


def new_http(
    base_url: str,
    key: str,
    proxy: str | None,
    transport: httpx.AsyncBaseTransport | None = None,
    *,
    auth_header: str | None = None,
) -> httpx.AsyncClient:
    import httpx

    return httpx.AsyncClient(
        base_url=base_url,
        headers={auth_header: key}
        if auth_header
        else ({"Authorization": f"Bearer {key}"} if key else {}),
        timeout=None,
        follow_redirects=False,
        transport=transport,
        proxy=proxy,
        trust_env=False,
    )


async def post_json(
    http: httpx.AsyncClient, path: str, body: dict[str, Any], limit: int
) -> dict[str, Any]:
    import json

    async with http.stream("POST", path, json=body) as response:
        response.raise_for_status()
        data = bytearray()
        async for chunk in response.aiter_bytes():
            if len(data) + len(chunk) > limit:
                raise InferenceError("response_too_large")
            data.extend(chunk)
        try:
            obj = json.loads(data)
        except (ValueError, RecursionError):
            raise InferenceError("invalid_response") from None
        if not isinstance(obj, dict) or "error" in obj:
            raise InferenceError("invalid_response")
        return obj


def new_client(
    base_url: str, api_key: str, *, proxy: str | None, retry: bool
) -> AsyncOpenAI:
    try:
        from openai import AsyncOpenAI, DefaultAsyncHttpxClient
    except ModuleNotFoundError as exc:
        if exc.name != "openai":
            raise
        raise ProviderUnavailableError(
            'python -m pip install "yawn-inference[openai]"'
        ) from None

    options: dict[str, Any] = {}
    if proxy and urlparse(base_url).scheme != "https":
        raise ValueError("使用代理池时提供商必须配置 HTTPS")
    try:
        options["http_client"] = DefaultAsyncHttpxClient(
            proxy=proxy, trust_env=False, follow_redirects=False
        )
    except ValueError:
        raise ValueError("AI_PROXY_URL 格式不正确") from None
    if not retry:
        options["max_retries"] = 0
    return AsyncOpenAI(api_key=api_key, base_url=base_url, **options)


class ClientPool:
    """One pool per client owner. Credentials are never used as readable keys."""

    def __init__(self) -> None:
        self._pool: dict[tuple[str, str, str, str, bool], AsyncOpenAI] = {}
        self._direct: dict[str, httpx.AsyncClient] = {}
        self.unsupported_choices: set[str] = set()
        self._deepseek: DeepSeekClient | None = None

    def _sdk(self, provider: Provider) -> AsyncOpenAI:
        if provider.platform != "openai":
            raise InferenceError("unsupported_provider")
        return self.get(
            "default",
            provider.base_url,
            provider.key,
            proxy=provider.proxy,
            retry=False,
        )

    def _native(self, provider: Provider) -> DeepSeekClient:
        if self._deepseek is None:
            from .deepseek import DeepSeekClient

            self._deepseek = DeepSeekClient(
                provider.key, proxy=provider.proxy, base_url=provider.base_url
            )
            self._deepseek._http = self._http("default", provider)
        return self._deepseek

    def _http(self, name: str, provider: Provider) -> httpx.AsyncClient:
        # Client fixes the service for each route name for this pool's lifetime.
        if name not in self._direct:
            self._direct[name] = new_http(
                provider.base_url,
                provider.key,
                provider.proxy,
                auth_header=provider.auth_header,
            )
        return self._direct[name]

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
        active = [client.close() for client in self._pool.values()]
        direct = [client.aclose() for client in self._direct.values()]
        self._deepseek = None
        self._pool.clear()
        self._direct.clear()
        self.unsupported_choices.clear()
        if not active and not direct:
            return
        results = await _finish_close(
            asyncio.gather(*active, *direct, return_exceptions=True)
        )
        if failed := sum(
            isinstance(item, BaseException) for item in results[: len(active)]
        ):
            logger.warning("有 %s 个模型连接未能正常关闭", failed)
        for result in results[len(active) :]:
            if isinstance(result, BaseException):
                raise result
