# SPDX-License-Identifier: Apache-2.0
"""Model-specific contracts for the shared duplex session benchmark."""

from dataclasses import dataclass
from typing import Literal

ProfileName = Literal[
    "nemotron-voicechat-pr2188",
    "minicpmo-native-pr2377",
    "turn-based",
    "amphionlive-v1",
]
DEFAULT_PROFILE: ProfileName = "nemotron-voicechat-pr2188"
# note (luojiaxuan): "native" is the full-duplex session protocol with sglang.*
# receipts; "turn_based" is the session protocol with sglang.* receipts whose
# server takes turns by server VAD and answers each one.
Protocol = Literal["native", "turn_based"]


@dataclass(frozen=True, kw_only=True)
class DuplexProfile:
    native_unit_ms: int
    output_sample_rate: int
    stop_requires_eos: bool
    continuous_output: bool
    protocol: Protocol


# The profile of recordings made over the beta conversation wire, which this version no longer speaks.
BETA_WIRE_PROFILE = "qwen3-omni-half-duplex"

PROFILES: dict[ProfileName, DuplexProfile] = {
    "nemotron-voicechat-pr2188": DuplexProfile(
        native_unit_ms=80,
        output_sample_rate=22050,
        stop_requires_eos=True,
        continuous_output=True,
        protocol="native",
    ),
    "minicpmo-native-pr2377": DuplexProfile(
        native_unit_ms=1000,
        output_sample_rate=24000,
        stop_requires_eos=False,
        continuous_output=False,
        protocol="native",
    ),
    "turn-based": DuplexProfile(
        native_unit_ms=200,
        output_sample_rate=24000,
        stop_requires_eos=False,
        continuous_output=False,
        protocol="turn_based",
    ),
    "amphionlive-v1": DuplexProfile(
        native_unit_ms=80,
        output_sample_rate=48000,
        stop_requires_eos=False,
        continuous_output=False,
        protocol="native",
    ),
}


def recorded_profile(name: str) -> DuplexProfile:
    """The contract of the profile a recording names; one of the beta wire is refused, since its audio would read as silence."""
    if name == BETA_WIRE_PROFILE:
        raise ValueError(
            f"profile {name!r} recorded the beta conversation protocol; read the "
            "recording with the code of the revision that made it"
        )
    else:
        return PROFILES[name]
