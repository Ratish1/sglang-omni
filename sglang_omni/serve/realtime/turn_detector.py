# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from sglang_omni.audio.semantic_vad import SemanticEOUModel, SemanticTurnDetector
from sglang_omni.audio.turn_settings import SemanticVADConfig, TurnSettings, VADConfig
from sglang_omni.audio.vad import Emit, StreamingVAD


class TurnDetector(Protocol):
    def process(self, pcm_bytes: bytes) -> list[Emit]: ...

    def reset(self) -> None: ...


def detector_config(settings: TurnSettings) -> VADConfig | SemanticVADConfig:
    """What the detector for settings is built from; settings that agree here share one detector."""
    if settings.policy is None:
        return settings.detector
    else:
        return replace(
            settings.policy,
            speech_threshold=settings.detector.threshold,
            prefix_padding_ms=settings.detector.prefix_padding_ms,
            min_speech_duration_ms=settings.detector.min_speech_duration_ms,
        )


def build_turn_detector(
    settings: TurnSettings, smart_turn_model: SemanticEOUModel | None
) -> TurnDetector:
    config = detector_config(settings)
    if isinstance(config, VADConfig):
        return StreamingVAD(config)
    else:
        assert smart_turn_model is not None, "semantic_vad is offered with its model"
        return SemanticTurnDetector(smart_turn_model, config)
