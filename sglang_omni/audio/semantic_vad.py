# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from sglang_omni.audio.turn_settings import SemanticVADConfig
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
        self.speech_run_samples = 0
        self.silence_run_samples = 0
        self.utterance_audio = bytearray()

    def process(self, pcm_bytes: bytes) -> list[Emit]:
        emits: list[Emit] = []

        for frame_bytes in take_frames(self.leftover_pcm, pcm_bytes):
            self.samples_consumed += VAD_FRAME_SAMPLES
            speech = (
                self.speech_model.predict(frame_samples(frame_bytes), VAD_SAMPLE_RATE)
                >= self.config.speech_threshold
            )

            if speech:
                self.last_speech_offset = self.samples_consumed
                self.silence_run_samples = 0
                self.judge.forget_pause()
                self.utterance_audio.extend(frame_bytes)
                self.speech_run_samples += VAD_FRAME_SAMPLES
                speech_run_ms = self.speech_run_samples * 1000 // VAD_SAMPLE_RATE
                if (
                    not self.is_speech
                    and speech_run_ms >= self.config.min_speech_duration_ms
                ):
                    self.is_speech = True
                    run_start = self.samples_consumed - self.speech_run_samples
                    padding = self.config.prefix_padding_ms * VAD_SAMPLE_RATE // 1000
                    emits.append(
                        Emit(VADEvent.SPEECH_STARTED, max(0, run_start - padding))
                    )
                else:
                    pass
                continue
            else:
                self.speech_run_samples = 0

            if not self.is_speech:
                self.utterance_audio.clear()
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
        self.speech_run_samples = 0
        self.silence_run_samples = 0
        self.judge.reset()
        self.utterance_audio.clear()
        self.speech_model.reset()
