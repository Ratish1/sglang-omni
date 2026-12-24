# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from sglang_omni.audio.vad import (
    VAD_FRAME_SAMPLES,
    VAD_SAMPLE_RATE,
    Emit,
    SileroSpeechModel,
    SpeechProbabilityModel,
    VADEvent,
    frame_samples,
    take_frames,
)

logger = logging.getLogger(__name__)


class SemanticEOUModel(Protocol):
    def predict(self, audio: np.ndarray, sample_rate: int) -> float: ...


@dataclass(frozen=True)
class SemanticVADConfig:
    eagerness: str = "medium"
    speech_threshold: float = 0.5
    prefix_padding_ms: int = 300
    candidate_pause_ms: int = 160
    max_utterance_seconds: int = 8
    confidence_threshold: float = 0.88
    immediate_confidence_threshold: float = 0.97
    confidence_silence_ms: int = 640
    immediate_silence_ms: int = 250
    max_pause_ms: int = 2000
    fallback_silence_ms: int = 640

    @classmethod
    def from_eagerness(cls, eagerness: str) -> SemanticVADConfig:
        presets = {
            "low": {
                "confidence_threshold": 0.92,
                "immediate_confidence_threshold": 0.99,
                "confidence_silence_ms": 1200,
                "immediate_silence_ms": 500,
                "max_pause_ms": 3000,
                "fallback_silence_ms": 800,
            },
            "medium": {},
            "high": {
                "confidence_threshold": 0.80,
                "immediate_confidence_threshold": 0.93,
                "confidence_silence_ms": 320,
                "immediate_silence_ms": 200,
                "max_pause_ms": 1200,
                "fallback_silence_ms": 512,
            },
        }
        if eagerness not in presets:
            raise ValueError(f"Unsupported semantic VAD eagerness: {eagerness}")
        else:
            pass
        return cls(eagerness=eagerness, **presets[eagerness])

    def required_silence_ms(self, probability: float | None) -> int:
        """The silence that ends the turn after the end-of-turn model scored it probability; the longest pause when it did not score."""
        if probability is None:
            return self.max_pause_ms
        elif probability >= self.immediate_confidence_threshold:
            return max(self.candidate_pause_ms, self.immediate_silence_ms)
        elif probability >= self.confidence_threshold:
            return max(self.candidate_pause_ms, self.confidence_silence_ms)
        else:
            return self.max_pause_ms


def end_of_turn_probability(
    eou_model: SemanticEOUModel, pcm16: bytes, max_utterance_seconds: int
) -> float:
    """Score the last max_utterance_seconds of a 16 kHz pcm16 utterance."""
    audio = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
    return float(
        eou_model.predict(
            audio[-max_utterance_seconds * VAD_SAMPLE_RATE :], VAD_SAMPLE_RATE
        )
    )


class PauseJudge:
    """How long a pause has to last to end the turn: what the end-of-turn model's one score of it asks for, or a fixed time once the model has failed."""

    def __init__(self, eou_model: SemanticEOUModel) -> None:
        self.eou_model = eou_model
        self.probability: float | None = None
        self.is_model_broken = False

    def score(self, utterance_pcm: bytes, config: SemanticVADConfig) -> None:
        if self.is_model_broken:
            return
        else:
            pass
        try:
            self.probability = end_of_turn_probability(
                self.eou_model, utterance_pcm, config.max_utterance_seconds
            )
        except Exception:
            logger.warning(
                "Smart Turn inference failed; using fixed-silence fallback",
                exc_info=True,
            )
            self.is_model_broken = True

    def required_silence_ms(self, config: SemanticVADConfig) -> int:
        if self.is_model_broken:
            return config.fallback_silence_ms
        else:
            return config.required_silence_ms(self.probability)

    def forget_pause(self) -> None:
        self.probability = None

    def reset(self) -> None:
        self.probability = None
        self.is_model_broken = False


class SemanticTurnDetector:
    """Silero speech detection with Smart Turn end-of-utterance scoring."""

    def __init__(
        self,
        eou_model: SemanticEOUModel,
        config: SemanticVADConfig | None = None,
        *,
        speech_model: SpeechProbabilityModel | None = None,
    ) -> None:
        self.config = config or SemanticVADConfig()
        self.judge = PauseJudge(eou_model)
        self.speech_model = speech_model or SileroSpeechModel()
        self.leftover_pcm = bytearray()
        self.samples_consumed = 0
        self.is_speech = False
        self.last_speech_offset = 0
        self.silence_run_samples = 0
        self.utterance_audio = bytearray()

    def process(self, pcm_bytes: bytes) -> list[Emit]:
        emits: list[Emit] = []

        for frame_bytes in take_frames(self.leftover_pcm, pcm_bytes):
            frame_start = self.samples_consumed
            self.samples_consumed += VAD_FRAME_SAMPLES
            speech = (
                self.speech_model.predict(frame_samples(frame_bytes), VAD_SAMPLE_RATE)
                >= self.config.speech_threshold
            )

            if speech:
                self.last_speech_offset = self.samples_consumed
                self.silence_run_samples = 0
                self.judge.forget_pause()
                if not self.is_speech:
                    self.is_speech = True
                    self.utterance_audio.clear()
                    padding = self.config.prefix_padding_ms * VAD_SAMPLE_RATE // 1000
                    emits.append(
                        Emit(
                            VADEvent.SPEECH_STARTED,
                            max(0, frame_start - padding),
                        )
                    )
                else:
                    pass
                self.utterance_audio.extend(frame_bytes)
                continue
            else:
                pass

            if not self.is_speech:
                continue
            else:
                pass

            self.utterance_audio.extend(frame_bytes)
            self.silence_run_samples += VAD_FRAME_SAMPLES
            silence_ms = self.silence_run_samples * 1000 // VAD_SAMPLE_RATE

            if (
                self.judge.probability is None
                and silence_ms >= self.config.candidate_pause_ms
            ):
                self.judge.score(bytes(self.utterance_audio), self.config)
            else:
                pass
            if silence_ms >= self.judge.required_silence_ms(self.config):
                emits.append(self.end_turn())
            else:
                pass

        return emits

    def end_turn(self) -> Emit:
        self.is_speech = False
        self.silence_run_samples = 0
        self.judge.forget_pause()
        self.utterance_audio.clear()
        return Emit(VADEvent.SPEECH_STOPPED, self.last_speech_offset)

    def reset(self) -> None:
        self.leftover_pcm.clear()
        self.samples_consumed = 0
        self.is_speech = False
        self.last_speech_offset = 0
        self.silence_run_samples = 0
        self.judge.reset()
        self.utterance_audio.clear()
        self.speech_model.reset()
