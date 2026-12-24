# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from sglang_omni.audio.turn_settings import SemanticVADConfig, read_turn_detection
from sglang_omni.serve.realtime.completion_turns import (
    TURN_DEFAULTS,
    CompletionTurnAdapter,
    completion_turn_capabilities,
)
from sglang_omni.serve.realtime.types import ProtocolError
from tests.unit_test.fixtures.realtime_fakes import read_at_once


class FakeDetector:
    def __init__(self) -> None:
        self.reset_calls = 0

    def process(self, pcm_bytes: bytes) -> list:
        return []

    def reset(self) -> None:
        self.reset_calls += 1


def config(turn_detection: dict) -> dict:
    return {"audio": {"input": {"turn_detection": turn_detection}}}


def make_adapter(
    initial: FakeDetector,
    *,
    smart_turn_model=MagicMock(),
) -> CompletionTurnAdapter:
    with patch(
        "sglang_omni.serve.realtime.completion_turns.StreamingVAD",
        return_value=initial,
    ):
        adapter = CompletionTurnAdapter(
            MagicMock(), model_name="model", smart_turn_model=smart_turn_model
        )
    read_at_once(adapter)
    return adapter


@pytest.mark.asyncio
async def test_semantic_update_replaces_detector_and_clears_pending_audio():
    initial, semantic = FakeDetector(), FakeDetector()
    adapter = make_adapter(initial)
    adapter.audio_buffer.buf.extend(b"\x01\x00" * 32)
    with patch(
        "sglang_omni.serve.realtime.completion_turns.build_turn_detector",
        return_value=semantic,
    ):
        await adapter.update(config({"type": "semantic_vad", "eagerness": "medium"}))

    assert adapter.vad is semantic and initial.reset_calls == 1
    assert adapter.audio_buffer.is_empty()
    assert adapter.buffer_origin_samples == 32
    assert adapter.turns.type == "semantic_vad"


@pytest.mark.asyncio
async def test_semantic_update_ignores_a_silence_duration():
    initial = FakeDetector()
    adapter = make_adapter(initial)
    await adapter.update(
        config(
            {"type": "semantic_vad", "eagerness": "medium", "silence_duration_ms": 500}
        )
    )
    assert adapter.turns.type == "semantic_vad"
    assert adapter.turns == read_turn_detection(
        {"turn_detection": {"type": "semantic_vad"}}, TURN_DEFAULTS
    )


@pytest.mark.asyncio
async def test_a_setting_the_semantic_detector_does_not_read_keeps_its_audio():
    adapter = make_adapter(FakeDetector())
    await adapter.update(config({"type": "semantic_vad"}))
    active_detector = adapter.vad
    adapter.audio_buffer.buf.extend(b"\x01\x00")

    has_dropped_audio = await adapter.update(
        config({"type": "semantic_vad", "min_speech_duration_ms": 96})
    )
    assert not has_dropped_audio
    assert adapter.vad is active_detector
    assert not adapter.audio_buffer.is_empty()


@pytest.mark.asyncio
async def test_invalid_threshold_preserves_live_state():
    initial = FakeDetector()
    adapter = make_adapter(initial)
    adapter.audio_buffer.buf.extend(b"\x01\x00")

    with pytest.raises(ValueError):
        await adapter.update(config({"type": "server_vad", "threshold": 2.0}))
    assert adapter.vad is initial and initial.reset_calls == 0
    assert not adapter.audio_buffer.is_empty()
    assert adapter.turns.detector.threshold == 0.5


@pytest.mark.asyncio
async def test_same_type_partial_update_preserves_semantic_type():
    initial, replacement = FakeDetector(), FakeDetector()
    adapter = make_adapter(initial)
    adapter.turns = read_turn_detection(
        {"turn_detection": {"type": "semantic_vad", "eagerness": "low"}}, TURN_DEFAULTS
    )
    with patch(
        "sglang_omni.serve.realtime.completion_turns.build_turn_detector",
        return_value=replacement,
    ) as builder:
        await adapter.update(config({"type": "semantic_vad", "eagerness": "high"}))
    assert builder.call_args.args[0].policy == SemanticVADConfig.from_eagerness("high")
    assert adapter.vad is replacement


@pytest.mark.asyncio
async def test_detector_build_failure_preserves_audio_and_state():
    initial = FakeDetector()
    adapter = make_adapter(initial)
    adapter.audio_buffer.buf.extend(b"\x01\x00")
    loop = asyncio.get_running_loop()
    with (
        patch(
            "sglang_omni.serve.realtime.completion_turns.build_turn_detector",
            side_effect=RuntimeError("failed"),
        ),
        patch.object(loop, "call_exception_handler"),
        pytest.raises(ProtocolError) as error,
    ):
        await adapter.update(config({"type": "semantic_vad"}))
    assert error.value.code == "turn_detection_initialization_failed"
    assert adapter.vad is initial and initial.reset_calls == 0
    assert not adapter.audio_buffer.is_empty()
    assert adapter.turns.type == "server_vad"


def test_capabilities_offer_semantic_vad_only_with_smart_turn():
    assert completion_turn_capabilities(
        supports_audio_output=True, smart_turn_model=MagicMock()
    ).turn_control == ("server_vad", "semantic_vad")
    assert completion_turn_capabilities(
        supports_audio_output=False, smart_turn_model=None
    ).turn_control == ("server_vad",)
