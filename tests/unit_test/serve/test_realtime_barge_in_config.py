# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import pytest

from sglang_omni.audio.vad import Emit, VADEvent
from sglang_omni.serve.realtime import completion_turns
from sglang_omni.serve.realtime.completion_turns import CompletionTurnAdapter
from sglang_omni.serve.realtime.events import TurnDetection
from sglang_omni.serve.realtime.negotiation import merge_config
from sglang_omni.serve.realtime.turn_detector import TurnDetectorBuild
from tests.unit_test.fixtures.realtime_fakes import ReadQueue


class FakeVAD:
    def __init__(self, config: object | None = None) -> None: ...

    def reset(self) -> None: ...


def make_adapter(monkeypatch: pytest.MonkeyPatch) -> CompletionTurnAdapter:
    monkeypatch.setattr(completion_turns, "StreamingVAD", FakeVAD)
    adapter = CompletionTurnAdapter(
        object(),  # type: ignore[arg-type]
        model_name="qwen3-omni",
        smart_turn_model=None,
    )
    adapter.queue = ReadQueue()
    return adapter


def turn_detection_config(turn_detection: dict) -> dict:
    return {"audio": {"input": {"turn_detection": turn_detection}}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("interrupt_response", "expected_calls"),
    [(None, 1), (False, 0)],
)
async def test_speech_start_honors_interrupt_response(
    interrupt_response: bool | None,
    expected_calls: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_adapter(monkeypatch)
    adapter.output_modalities = ("text", "audio")
    adapter.turn_detection = TurnDetection(
        type="server_vad",
        interrupt_response=interrupt_response,
    )
    adapter.active_response_has_audio = True
    adapter.cancel_active_response = AsyncMock()  # type: ignore[method-assign]

    await adapter.handle_vad_emit(Emit(VADEvent.SPEECH_STARTED, 0))

    assert adapter.cancel_active_response.await_count == expected_calls


@pytest.mark.asyncio
async def test_partial_turn_detection_update_preserves_interrupt_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_adapter(monkeypatch)
    first = {
        "output_modalities": ["text", "audio"],
        **turn_detection_config({"type": "server_vad", "interrupt_response": False}),
    }
    await adapter.update(first)
    await adapter.update(merge_config(first, turn_detection_config({"threshold": 0.7})))

    turn_detection = adapter.turn_detection
    assert turn_detection is not None
    assert turn_detection.threshold == 0.7
    assert turn_detection.interrupt_response is False

    adapter.active_response_has_audio = True
    adapter.cancel_active_response = AsyncMock()  # type: ignore[method-assign]
    await adapter.handle_vad_emit(Emit(VADEvent.SPEECH_STARTED, 0))
    adapter.cancel_active_response.assert_not_awaited()


@pytest.mark.asyncio
async def test_interrupt_only_update_does_not_rebuild_semantic_detector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_adapter(monkeypatch)
    builder = Mock(side_effect=AssertionError("detector should not rebuild"))
    monkeypatch.setattr(completion_turns, "build_turn_detector", builder)
    active_detector = adapter.vad
    current = turn_detection_config(
        {"type": "semantic_vad", "eagerness": "high", "interrupt_response": True}
    )
    adapter.turn_detection = TurnDetection.model_validate(
        current["audio"]["input"]["turn_detection"]
    )

    await adapter.update(
        merge_config(current, turn_detection_config({"interrupt_response": False}))
    )

    assert adapter.vad is active_detector
    builder.assert_not_called()
    assert adapter.turn_detection.eagerness == "high"
    assert adapter.turn_detection.interrupt_response is False


@pytest.mark.asyncio
async def test_type_switch_preserves_interrupt_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_adapter(monkeypatch)
    semantic_detector = FakeVAD()
    builder = Mock(
        return_value=TurnDetectorBuild(
            semantic_detector,
            {
                "type": "semantic_vad",
                "eagerness": "medium",
                "interrupt_response": False,
            },
        )
    )
    monkeypatch.setattr(completion_turns, "build_turn_detector", builder)
    current = turn_detection_config(
        {"type": "server_vad", "silence_duration_ms": 800, "interrupt_response": False}
    )
    adapter.turn_detection = TurnDetection.model_validate(
        current["audio"]["input"]["turn_detection"]
    )

    await adapter.update(
        merge_config(current, turn_detection_config({"type": "semantic_vad"}))
    )

    assert builder.call_args.args[0]["type"] == "semantic_vad"
    assert builder.call_args.args[0]["interrupt_response"] is False
    assert adapter.vad is semantic_detector
    assert adapter.turn_detection.interrupt_response is False
