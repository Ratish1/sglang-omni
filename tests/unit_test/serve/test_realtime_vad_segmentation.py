# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from sglang_omni.audio.vad import Emit, VADEvent
from sglang_omni.serve.realtime import completion_turns
from sglang_omni.serve.realtime.completion_turns import CompletionTurnAdapter
from sglang_omni.serve.realtime.output import SpeechStarted, SpeechStopped
from sglang_omni.serve.realtime.types import Unit
from tests.unit_test.fixtures.realtime_fakes import read_at_once


class StopStartVAD:
    def __init__(self) -> None:
        self.reset_calls = 0

    def process(self, pcm: bytes) -> list[Emit]:
        return [
            Emit(VADEvent.SPEECH_STOPPED, 512),
            Emit(VADEvent.SPEECH_STARTED, 1024),
        ]

    def reset(self) -> None:
        self.reset_calls += 1


@pytest.mark.asyncio
async def test_stop_then_start_in_one_append_retains_the_next_utterance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vad = StopStartVAD()
    monkeypatch.setattr(completion_turns, "StreamingVAD", lambda config: vad)
    adapter = CompletionTurnAdapter(
        object(),  # type: ignore[arg-type]
        model_name="qwen3-omni",
        smart_turn_model=None,
    )
    read_at_once(adapter)
    adapter.output_modalities = ("text", "audio")
    adapter.utterance_start_byte = 0
    adapter.utterance_item_id = "first-item"
    response_started = asyncio.Event()

    async def run_turn(_item_id: str, payload: str) -> None:
        response_started.set()

    adapter.run_turn = AsyncMock(side_effect=run_turn)  # type: ignore[method-assign]
    pcm = bytes(4096)

    await adapter.process(Unit(0, 0, pcm, len(pcm) // 2))

    assert adapter.audio_buffer.num_bytes == 3072
    assert adapter.buffer_origin_samples == 512
    assert vad.reset_calls == 0
    assert adapter.utterance_start_byte == 1024
    assert not adapter.speech_idle.is_set()
    events = [event for event, _ in adapter.output_sink.outputs]
    stopped = next(event for event in events if isinstance(event, SpeechStopped))
    started = next(event for event in events if isinstance(event, SpeechStarted))
    assert stopped.audio_end_ms == 32
    assert started.audio_start_ms == 64

    await adapter.handle_vad_emit(Emit(VADEvent.SPEECH_STOPPED, 1536))
    await asyncio.wait_for(response_started.wait(), 1)
    await adapter.close()
