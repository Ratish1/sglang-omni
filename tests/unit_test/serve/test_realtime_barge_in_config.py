# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import pytest

from sglang_omni.audio.turn_settings import read_turn_detection
from sglang_omni.audio.vad import Emit, VADEvent
from sglang_omni.serve.realtime import completion_turns
from sglang_omni.serve.realtime.completion_turns import (
    TURN_DEFAULTS,
    CompletionTurnAdapter,
)
from sglang_omni.serve.realtime.negotiation import merge_config
from tests.unit_test.fixtures.realtime_fakes import read_at_once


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
    read_at_once(adapter)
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
    await adapter.update(
        {
            "output_modalities": ["text", "audio"],
            **turn_detection_config(
                {"type": "server_vad", "interrupt_response": interrupt_response}
            ),
        }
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

    assert adapter.turns.detector.threshold == 0.7
    assert adapter.turns.interrupts_reply is False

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
    adapter.turns = read_turn_detection(current["audio"]["input"], TURN_DEFAULTS)

    await adapter.update(
        merge_config(current, turn_detection_config({"interrupt_response": False}))
    )

    assert adapter.vad is active_detector
    builder.assert_not_called()
    assert adapter.turns.policy.eagerness == "high"
    assert adapter.turns.interrupts_reply is False


@pytest.mark.asyncio
async def test_type_switch_preserves_interrupt_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = make_adapter(monkeypatch)
    semantic_detector = FakeVAD()
    builder = Mock(return_value=semantic_detector)
    monkeypatch.setattr(completion_turns, "build_turn_detector", builder)
    current = turn_detection_config(
        {"type": "server_vad", "silence_duration_ms": 800, "interrupt_response": False}
    )
    adapter.turns = read_turn_detection(current["audio"]["input"], TURN_DEFAULTS)

    await adapter.update(
        merge_config(current, turn_detection_config({"type": "semantic_vad"}))
    )

    assert builder.call_args.args[0].type == "semantic_vad"
    assert adapter.vad is semantic_detector
    assert adapter.turns.interrupts_reply is False
