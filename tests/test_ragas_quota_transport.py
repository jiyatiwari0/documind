"""Tests for RAGAS judge preprocessing and QuotaPacingAsyncTransport."""

from __future__ import annotations

import asyncio
import json

import httpx

from eval.quota_transport import QuotaPacingAsyncTransport, parse_retry_after_seconds
from eval.ragas_eval import (
    contextualize_short_reference,
    prepare_judge_samples,
    preprocess_judge_text,
)


def test_judge_preprocessing_and_contextualized_reference() -> None:
    cleaned = preprocess_judge_text("**Revenue** was\xa0₹2,40,893 crore [S1] [S2].")
    assert cleaned == "Revenue was ₹2,40,893 crore."

    expanded = contextualize_short_reference(
        "What was TCS's consolidated revenue in 2023-24?",
        "₹2,40,893 crore",
    )
    assert expanded == "TCS's consolidated revenue in 2023-24 was ₹2,40,893 crore."

    samples = prepare_judge_samples(
        [
            {
                "id": "Q09",
                "question": "What was TCS's consolidated revenue in 2023-24?",
                "answer": "**₹2,40,893 crore** [S1]",
                "reference_answer": "₹2,40,893 crore",
                "contexts": ["Ctx 1 [S1] " + ("x" * 200), "Ctx 2", "Ctx 3"],
            }
        ],
        contextualize_refs=True,
        max_contexts=2,
        max_context_chars=25,
    )
    assert len(samples[0].contexts) == 2
    assert len(samples[0].contexts[0]) <= 25
    assert "[S1]" not in samples[0].answer


class _StubTransport(httpx.AsyncBaseTransport):
    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        resp = self._responses[self.calls]
        self.calls += 1
        return resp


def test_quota_transport_retries_short_429_and_passes_through_long_429() -> None:
    sleeps: list[float] = []
    now = [100.0]

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    stub_short = _StubTransport(
        [
            httpx.Response(429, headers={"Retry-After": "1.5"}, content=b"rate limited"),
            httpx.Response(
                200,
                content=json.dumps({"usage": {"completion_tokens": 120}}).encode(),
            ),
        ]
    )
    transport = QuotaPacingAsyncTransport(
        wrapped=stub_short,
        tpm_limit=1000,
        reserved_headroom=100,
        max_retry_wait_seconds=10.0,
        clock=lambda: now[0],
        sleeper=fake_sleep,
    )

    async def _run():
        async with httpx.AsyncClient(transport=transport) as client:
            return await client.post("https://api.groq.com/openai/v1/chat/completions")

    resp = asyncio.run(_run())
    assert resp.status_code == 200
    assert stub_short.calls == 2
    assert 1.5 in sleeps

    # Long wait (> max_retry_wait_seconds) passes through without sleeping
    sleeps.clear()
    stub_long = _StubTransport(
        [
            httpx.Response(
                429,
                content=b"Rate limit reached, please try again in 2m10s.",
            )
        ]
    )
    transport_long = QuotaPacingAsyncTransport(
        wrapped=stub_long,
        max_retry_wait_seconds=10.0,
        clock=lambda: now[0],
        sleeper=fake_sleep,
    )

    async def _run_long():
        async with httpx.AsyncClient(transport=transport_long) as client:
            return await client.post("https://api.groq.com/openai/v1/chat/completions")

    resp_long = asyncio.run(_run_long())
    assert resp_long.status_code == 429
    assert sleeps == []
    assert parse_retry_after_seconds(resp_long) == 130.0
