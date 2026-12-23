# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from sglang_omni.client.types import CompletionStreamChunk
from sglang_omni.serve.realtime import completion_turns
from sglang_omni.serve.realtime.completion_turns import CompletionTurnAdapter
from sglang_omni.serve.realtime.output import ResponseFinished
from tests.unit_test.fixtures.realtime_fakes import read_at_once


class FakeVAD:
    def __init__(self, config: object | None = None) -> None: ...

    def reset(self) -> None: ...


class StreamingClient:
    def __init__(self) -> None:
        self.aborted: list[str] = []
        self.streaming = asyncio.Event()
        self.proceed = asyncio.Event()
        self.finished = asyncio.Event()

    async def completion_stream(
        self, request: Any, *, request_id: str, audio_format: str = "wav"
    ) -> AsyncIterator[CompletionStreamChunk]:
        yield CompletionStreamChunk(
            request_id="request", modality="text", text="answer"
        )
        self.streaming.set()
        await self.proceed.wait()
        yield CompletionStreamChunk(
            request_id="request", modality="audio", audio_b64="AQI="
        )
        self.finished.set()

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


@pytest.mark.asyncio
async def test_completion_wins_if_cancel_arrives_after_the_stream_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(completion_turns, "StreamingVAD", FakeVAD)
    client = StreamingClient()
    adapter = CompletionTurnAdapter(
        client,  # type: ignore[arg-type]
        model_name="qwen3-omni",
        smart_turn_model=None,
    )
    read_at_once(adapter)
    adapter.output_modalities = ("text", "audio")
    response = asyncio.create_task(adapter.run_response("audio"))
    await client.streaming.wait()
    await adapter.response_state_lock.acquire()
    client.proceed.set()
    await client.finished.wait()
    for _ in range(5):
        await asyncio.sleep(0)
    cancel = asyncio.create_task(adapter.cancel_active_response("interrupted"))
    await asyncio.sleep(0)
    adapter.response_state_lock.release()

    assert (await response).text == "answer"
    await cancel
    assert client.aborted == []
    finished = [
        event
        for event, _ in adapter.output_sink.outputs
        if isinstance(event, ResponseFinished)
    ]
    assert [event.status for event in finished] == ["completed"]
