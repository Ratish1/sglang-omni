# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from sglang_omni.serve.realtime.completion_turns import (
    CompletionTurnAdapter,
    completion_turn_capabilities,
)
from sglang_omni.serve.realtime.events import TurnDetection
from sglang_omni.serve.realtime.turn_detector import TurnDetectorBuild
from sglang_omni.serve.realtime.types import ProtocolError
from tests.unit_test.fixtures.realtime_fakes import ReadQueue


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
    adapter.queue = ReadQueue()
    return adapter


@pytest.mark.asyncio
async def test_semantic_update_replaces_detector_and_clears_pending_audio():
    initial, semantic = FakeDetector(), FakeDetector()
    adapter = make_adapter(initial)
    adapter.audio_buffer.buf.extend(b"\x01\x00" * 32)
    build = TurnDetectorBuild(semantic, {"type": "semantic_vad", "eagerness": "medium"})
    with patch(
        "sglang_omni.serve.realtime.completion_turns.build_turn_detector",
        return_value=build,
    ):
        await adapter.update(config({"type": "semantic_vad", "eagerness": "medium"}))

    assert adapter.vad is semantic and initial.reset_calls == 1
    assert adapter.audio_buffer.is_empty()
    assert adapter.buffer_origin_samples == 32
    assert adapter.turn_detection.type == "semantic_vad"


@pytest.mark.asyncio
async def test_unavailable_semantic_model_reports_effective_server_vad():
    initial, unused = FakeDetector(), FakeDetector()
    adapter = make_adapter(initial, smart_turn_model=None)
    adapter.audio_buffer.buf.extend(b"\x01\x00")
    build = TurnDetectorBuild(unused, {"type": "server_vad", "eagerness": None})
    with patch(
        "sglang_omni.serve.realtime.completion_turns.build_turn_detector",
        return_value=build,
    ):
        await adapter.update(config({"type": "semantic_vad", "eagerness": "high"}))

    assert adapter.vad is initial and initial.reset_calls == 0
    assert not adapter.audio_buffer.is_empty()
    assert adapter.turn_detection.type == "server_vad"


@pytest.mark.asyncio
async def test_semantic_update_ignores_a_silence_duration():
    initial = FakeDetector()
    adapter = make_adapter(initial)
    await adapter.update(
        config(
            {"type": "semantic_vad", "eagerness": "medium", "silence_duration_ms": 500}
        )
    )
    assert adapter.turn_detection.type == "semantic_vad"
    assert adapter.turn_detection.silence_duration_ms is None


@pytest.mark.asyncio
async def test_invalid_threshold_preserves_live_state():
    initial = FakeDetector()
    adapter = make_adapter(initial)
    adapter.audio_buffer.buf.extend(b"\x01\x00")

    with pytest.raises(ProtocolError):
        await adapter.update(config({"type": "server_vad", "threshold": 2.0}))
    assert adapter.vad is initial and initial.reset_calls == 0
    assert not adapter.audio_buffer.is_empty()
    assert adapter.turn_detection is None


@pytest.mark.asyncio
async def test_same_type_partial_update_preserves_semantic_type():
    initial, replacement = FakeDetector(), FakeDetector()
    adapter = make_adapter(initial)
    adapter.turn_detection = TurnDetection(type="semantic_vad", eagerness="low")
    build = TurnDetectorBuild(
        replacement, {"type": "semantic_vad", "eagerness": "high"}
    )
    with patch(
        "sglang_omni.serve.realtime.completion_turns.build_turn_detector",
        return_value=build,
    ) as builder:
        await adapter.update(config({"type": "semantic_vad", "eagerness": "high"}))
    assert builder.call_args.args[0] == {"type": "semantic_vad", "eagerness": "high"}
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
    assert adapter.turn_detection is None


def test_capabilities_offer_semantic_vad_only_with_smart_turn():
    assert completion_turn_capabilities(
        supports_audio_output=True, smart_turn_model=MagicMock()
    ).turn_control == ("server_vad", "semantic_vad")
    assert completion_turn_capabilities(
        supports_audio_output=False, smart_turn_model=None
    ).turn_control == ("server_vad",)
