"""Quota-pacing asynchronous HTTP transport for low-tier Groq TPM limits."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import deque
from typing import Awaitable, Callable

import httpx


def parse_retry_after_seconds(response: httpx.Response) -> float | None:
    """Extract wait duration in seconds from Retry-After header or Groq error body."""
    header_val = response.headers.get("retry-after") or response.headers.get("Retry-After")
    if header_val:
        try:
            return max(0.0, float(header_val))
        except ValueError:
            pass

    try:
        body_text = response.text
    except Exception:
        return None

    m = re.search(
        r"try\s+again\s+in\s+(?:(\d+)m)?(\d+(?:\.\d+)?)s",
        body_text,
        re.IGNORECASE,
    )
    if m:
        minutes = float(m.group(1) or 0.0)
        seconds = float(m.group(2))
        return minutes * 60.0 + seconds
    return None


class QuotaPacingAsyncTransport(httpx.AsyncBaseTransport):
    """Serializes async LLM HTTP calls, paces a rolling 65s TPM window, and retries short 429s."""

    def __init__(
        self,
        wrapped: httpx.AsyncBaseTransport | None = None,
        *,
        tpm_limit: int = 8000,
        reserved_headroom: int = 800,
        window_seconds: float = 65.0,
        max_retry_wait_seconds: float = 60.0,
        max_429_retries: int = 3,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._wrapped = wrapped or httpx.AsyncHTTPTransport()
        self.tpm_limit = tpm_limit
        self.reserved_headroom = reserved_headroom
        self.window_seconds = window_seconds
        self.max_retry_wait_seconds = max_retry_wait_seconds
        self.max_429_retries = max_429_retries
        self._clock = clock or time.monotonic
        self._sleep = sleeper or asyncio.sleep
        self._lock = asyncio.Lock()
        self._usage_log: deque[tuple[float, int]] = deque()

    def _prune_window(self, now: float) -> int:
        cutoff = now - self.window_seconds
        while self._usage_log and self._usage_log[0][0] <= cutoff:
            self._usage_log.popleft()
        return sum(tokens for _, tokens in self._usage_log)

    def _extract_completion_tokens(self, response: httpx.Response) -> int:
        try:
            data = json.loads(response.content.decode("utf-8"))
            usage = data.get("usage") or {}
            tokens = int(usage.get("completion_tokens") or usage.get("total_tokens") or 0)
            return max(0, tokens)
        except Exception:
            return 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        async with self._lock:
            for attempt in range(self.max_429_retries + 1):
                now = self._clock()
                used = self._prune_window(now)
                budget = max(0, self.tpm_limit - self.reserved_headroom)
                if used >= budget and self._usage_log:
                    oldest_ts = self._usage_log[0][0]
                    wait_s = max(0.05, (oldest_ts + self.window_seconds) - now)
                    if wait_s <= self.max_retry_wait_seconds:
                        await self._sleep(wait_s)
                        self._prune_window(self._clock())

                response = await self._wrapped.handle_async_request(request)
                if response.status_code != 429:
                    tokens = self._extract_completion_tokens(response)
                    if tokens > 0:
                        self._usage_log.append((self._clock(), tokens))
                    return response

                retry_wait = parse_retry_after_seconds(response)
                if retry_wait is None:
                    retry_wait = min(5.0 * (attempt + 1), self.max_retry_wait_seconds)

                # Long waits pass through so the outer runner can save a checkpoint and stop cleanly
                if retry_wait > self.max_retry_wait_seconds or attempt >= self.max_429_retries:
                    return response

                await response.aclose()
                await self._sleep(retry_wait)

            return response  # pragma: no cover

    async def aclose(self) -> None:
        await self._wrapped.aclose()
