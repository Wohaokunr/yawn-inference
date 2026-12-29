"""Shared admission and queue timing for generation, streams and decisions."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@dataclass(slots=True)
class _Waits:
    calls: int = 0
    queued: int = 0
    timeouts: int = 0
    total: float = 0.0
    longest: float = 0.0

    def record(self, seconds: float, timed_out: bool) -> None:
        ms = seconds * 1000
        self.calls += 1
        self.queued += ms >= 5.0
        self.timeouts += timed_out
        self.total += ms
        self.longest = max(self.longest, ms)

    def snapshot(self) -> dict[str, int | float]:
        return {
            "calls": self.calls,
            "queued": self.queued,
            "queue_timeouts": self.timeouts,
            "avg_wait_ms": round(self.total / self.calls, 1) if self.calls else 0.0,
            "max_wait_ms": round(self.longest, 1),
        }


class RequestQueue:
    """Share one instance across endpoints. Background jobs acquire their cap first."""

    def __init__(self, limit: int, background: int) -> None:
        if (
            type(limit) is not int
            or type(background) is not int
            or not 0 < background <= limit
        ):
            raise ValueError("Expected 0 < background <= limit")
        self._capacity = asyncio.Semaphore(limit)
        self._background = asyncio.Semaphore(background)
        self._background_slots = background
        self._waits = {"interactive": _Waits(), "background": _Waits()}

    @asynccontextmanager
    async def slot(
        self, timeout: float, *, priority: str = "interactive"
    ) -> AsyncIterator[float]:
        """Yield the time left for inference after waiting for both limits."""
        from anyio import move_on_after

        stats = self._waits[priority]
        clock = asyncio.get_running_loop().time
        start = clock()
        async with AsyncExitStack() as held:
            # A single cancel scope keeps admission in the calling task.
            with move_on_after(timeout) as scope:
                if priority == "background":
                    await held.enter_async_context(self._background)
                await held.enter_async_context(self._capacity)
            elapsed = clock() - start
            remaining = timeout - elapsed
            timed_out = scope.cancel_called or remaining <= 0
            stats.record(elapsed, timed_out)
            if timed_out:
                raise asyncio.TimeoutError
            yield remaining

    def snapshot(self) -> dict[str, Any]:
        return {
            "background_slots": self._background_slots,
            "lanes": {name: lane.snapshot() for name, lane in self._waits.items()},
        }
