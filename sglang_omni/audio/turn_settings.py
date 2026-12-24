# SPDX-License-Identifier: Apache-2.0
"""How a session's turns are detected; free of torch, so a pipeline config may import it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field

# What a client may ask of its turns.
SpeechThreshold = Annotated[float, Field(ge=0, le=1)]
Milliseconds = Annotated[int, Field(ge=0)]
Eagerness = Literal["low", "medium", "high", "auto"]


@dataclass
class VADConfig:
    """Mirrors OpenAI Realtime turn_detection (server_vad mode)."""

    # Probs greater than threshold are considered speech
    threshold: float = 0.5
    # Prefix padding in milliseconds
    prefix_padding_ms: int = 300
    # Silence duration in milliseconds
    silence_duration_ms: int = 500
    # Voices this many dB below the last utterance start no speech; None turns this off
    background_margin_db: float | None = None
    pause_duration_ms: int | None = None
    # Speech starts once it has lasted this long without a pause; 0 starts it at its first frame
    min_speech_duration_ms: int = 0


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
