# SPDX-License-Identifier: Apache-2.0
"""How the turns of a Fish session end, by its merged turn_detection setting."""

import pytest

from sglang_omni.audio.turn_settings import TurnSettings, read_turn_detection
from sglang_omni.models.fish_realtime.atd_node import FISH_ATD_PORTS, FISH_TURN_DEFAULTS
from sglang_omni.serve.realtime.negotiation import SessionNegotiation, merge_config
from sglang_omni.serve.realtime.session_bridge import capabilities_of, session_params
from sglang_omni.serve.realtime.types import ProtocolError, RuntimeLimits


def session_with(*turn_detections: dict) -> TurnSettings:
    config = {"type": "realtime"}
    for turn_detection in turn_detections:
        config = merge_config(
            config, {"audio": {"input": {"turn_detection": turn_detection}}}
        )
    return read_turn_detection(session_params(config), FISH_TURN_DEFAULTS)


def test_a_tuned_server_vad_session_switches_to_semantic_vad():
    settings = session_with(
        {"type": "server_vad", "silence_duration_ms": 600}, {"type": "semantic_vad"}
    )
    assert settings.type == "semantic_vad"


def test_server_vad_fields_without_a_type_select_server_vad():
    settings = session_with({"threshold": 0.7, "min_speech_duration_ms": 96})
    detector = settings.detector
    assert (settings.type, detector.threshold, detector.min_speech_duration_ms) == (
        "server_vad",
        0.7,
        96,
    )


def test_semantic_vad_rejects_eagerness():
    with pytest.raises(ValueError):
        session_with({"type": "semantic_vad", "eagerness": "high"})


def fish_negotiation() -> SessionNegotiation:
    return SessionNegotiation(
        model="fish",
        capabilities=capabilities_of(FISH_ATD_PORTS),
        limits=RuntimeLimits(),
    )


def test_the_session_refuses_an_eagerness_before_the_fish_stage_sees_it():
    turn_detection = {"type": "semantic_vad", "eagerness": "high"}
    with pytest.raises(ProtocolError) as info:
        fish_negotiation().negotiate(
            {}, "CREATED", {"audio": {"input": {"turn_detection": turn_detection}}}
        )
    assert info.value.code == "not_applicable"
    assert info.value.param == "session.audio.input.turn_detection"


@pytest.mark.parametrize(
    ("turn_detection", "shown"),
    [
        ({"type": "semantic_vad", "threshold": 0.7}, {"type": "semantic_vad"}),
        (
            {"threshold": 0.7, "prefix_padding_ms": 100},
            {
                "type": "server_vad",
                "threshold": 0.7,
                "silence_duration_ms": 800,
                "min_speech_duration_ms": 0,
            },
        ),
    ],
)
def test_the_client_is_shown_only_what_fish_goes_by(turn_detection, shown):
    config = {"audio": {"input": {"turn_detection": turn_detection}}}
    assert fish_negotiation().turn_detection_in_effect(config) == {
        **shown,
        "interrupt_response": True,
    }
