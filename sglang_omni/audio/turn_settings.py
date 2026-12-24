# SPDX-License-Identifier: Apache-2.0
"""How a session's turns are detected; free of torch, so a pipeline config may import it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter
from typing_extensions import TypedDict

from sglang_omni.audio.segmentation import MinimumSpeechDurationMs
from sglang_omni.proto.streams import SEMANTIC_VAD, SERVER_VAD

# What a client may ask of its turns.
SpeechThreshold = Annotated[float, Field(ge=0, le=1)]
Milliseconds = Annotated[int, Field(ge=0)]
Eagerness = Literal["low", "medium", "high", "auto"]
TurnDetectionKind = Literal["server_vad", "semantic_vad"]
# The fields of turn_detection a speech detector reads, under the names VADConfig has.
DETECTOR_FIELDS = (
    "threshold",
    "prefix_padding_ms",
    "silence_duration_ms",
    "min_speech_duration_ms",
)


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

    @classmethod
    def from_options(cls, options: object) -> VADConfig:
        """The detector a stage's options describe; an option that is None leaves the detector's own value."""
        return cls(
            **{
                setting.name: value
                for setting in fields(cls)
                if (value := getattr(options, setting.name, None)) is not None
            }
        )


@dataclass(frozen=True)
class SemanticVADConfig:
    eagerness: str = "medium"
    speech_threshold: float = 0.5
    prefix_padding_ms: int = 300
    min_speech_duration_ms: int = 0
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


class TurnDetectionConfig(TypedDict, total=False):
    """turn_detection as a client writes it; a field that is None or absent is the deployment's to choose."""

    type: str
    threshold: SpeechThreshold | None
    prefix_padding_ms: Milliseconds | None
    silence_duration_ms: Milliseconds | None
    min_speech_duration_ms: MinimumSpeechDurationMs | None
    eagerness: Eagerness | None
    interrupt_response: bool


CONFIG_CHECK = TypeAdapter(TurnDetectionConfig)


@dataclass(frozen=True, kw_only=True)
class TurnDetectionDefaults:
    """What a deployment lets a session ask of its turns, and what it chooses where the session leaves that open."""

    types: tuple[TurnDetectionKind, ...] = (SERVER_VAD,)
    # Without turn_detection, and in one that names no type.
    unset_type: TurnDetectionKind = SERVER_VAD
    untyped_type: TurnDetectionKind = SERVER_VAD
    detector: VADConfig = field(default_factory=VADConfig)
    # The fields that detector goes by.
    detector_fields: tuple[str, ...] = DETECTOR_FIELDS
    # None where semantic_vad is the model's own and has no eagerness to set.
    eagerness: str | None = "medium"
    # Where False, speech interrupts a reply whatever interrupt_response says.
    takes_interrupt_response: bool = False


@dataclass(frozen=True, kw_only=True)
class TurnSettings:
    """How the server ends a session's turns: after the detector's silence, or, for semantic_vad, where a model takes a pause for the end, by a policy if the model scores pauses."""

    type: TurnDetectionKind
    detector: VADConfig
    policy: SemanticVADConfig | None = None
    interrupts_reply: bool = True


def read_turn_detection(
    settings: Mapping[str, object], defaults: TurnDetectionDefaults
) -> TurnSettings | None:
    """The turn_detection of a session's settings, read whole against the deployment's defaults; None when the client ends the turns itself."""
    if "turn_detection" not in settings:
        requested = TurnDetectionConfig(type=defaults.unset_type)
    elif settings["turn_detection"] is None:
        return None
    elif isinstance(settings["turn_detection"], Mapping):
        requested = CONFIG_CHECK.validate_python(dict(settings["turn_detection"]))
    else:
        raise ValueError("turn_detection must be an object")
    given = {
        name: requested[name]
        for name in DETECTOR_FIELDS
        if requested.get(name) is not None
    }
    kind = requested.get("type", defaults.untyped_type)
    eagerness = requested.get("eagerness")
    if kind not in (SERVER_VAD, SEMANTIC_VAD):
        raise ValueError(f"turn_detection has no type {kind!r}")
    elif eagerness is not None and defaults.eagerness is None:
        raise ValueError("semantic_vad has no eagerness to set here")
    else:
        pass
    if kind == SEMANTIC_VAD:
        # A pause the end-of-turn model scores is not the silence that ends a server_vad turn.
        given.pop("silence_duration_ms", None)
    else:
        pass
    if kind == SEMANTIC_VAD and defaults.eagerness is not None:
        policy = SemanticVADConfig.from_eagerness(
            defaults.eagerness if eagerness in (None, "auto") else eagerness
        )
    else:
        policy = None
    return TurnSettings(
        type=kind,
        detector=replace(defaults.detector, **given),
        policy=policy,
        interrupts_reply=(
            not defaults.takes_interrupt_response
            or requested.get("interrupt_response", True)
        ),
    )


def turn_detection_in_effect(
    settings: Mapping[str, object], defaults: TurnDetectionDefaults
) -> dict[str, object] | None:
    """The turn_detection a client is shown: what its session goes by, whether the client or the deployment chose it."""
    turns = read_turn_detection(settings, defaults)
    if turns is None:
        return None
    elif turns.type == SEMANTIC_VAD and turns.policy is None:
        chosen = {}
    else:
        chosen = {
            name: getattr(turns.detector, name) for name in defaults.detector_fields
        }
    if turns.policy is None:
        pass
    else:
        del chosen["silence_duration_ms"]
        chosen["eagerness"] = turns.policy.eagerness
    return {"type": turns.type, **chosen, "interrupt_response": turns.interrupts_reply}


@dataclass(kw_only=True)
class RequestedTurns:
    """What a session asked of its turns so far. An update changes the fields it names, as session.update does, and a null forgets them all."""

    defaults: TurnDetectionDefaults
    # The session's settings as far as they name turn_detection.
    requested: Mapping[str, object] = field(default_factory=dict)

    def read(self, settings: Mapping[str, object]) -> TurnSettings | None:
        """The turn settings in force once settings are applied."""
        if "turn_detection" in settings:
            current = self.requested.get("turn_detection")
            update = settings["turn_detection"]
            if isinstance(current, Mapping) and isinstance(update, Mapping):
                update = {**current, **update}
            else:
                pass
            self.requested = {"turn_detection": update}
        else:
            pass
        return read_turn_detection(self.requested, self.defaults)
