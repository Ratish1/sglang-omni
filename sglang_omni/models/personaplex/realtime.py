# SPDX-License-Identifier: Apache-2.0
"""Serves PersonaPlex over /v1/realtime as a native full-duplex session."""

from __future__ import annotations

from sglang_omni.client.client import Client
from sglang_omni.models.personaplex.architecture import SAMPLE_RATE, SAMPLES_PER_FRAME
from sglang_omni.models.personaplex.config import (
    PersonaPlexSessionPipelineConfig,
    PersonaPlexSessionSampling,
)
from sglang_omni.models.personaplex.prompts import packaged_voices
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.streams import PCM16, AudioPort, SessionPorts
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import ReplyFormat
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.session_bridge import SessionBridge
from sglang_omni.serve.realtime.types import MS_PER_SECOND, Capabilities


def build_session_request(
    config: PersonaPlexSessionPipelineConfig, session: SessionConfiguration
) -> OmniRequest:
    """The deployment's voice, role prompt and sampling under the session's own;
    the request takes offline PersonaPlex params."""
    extension = session.get("sglang", {})
    params = {
        **config.sampling.model_dump(exclude_none=True),
        **extension.get("sampling", {}),
    }
    for name, value in (
        ("voice", extension.get("voice", config.voice)),
        ("instructions", session.get("instructions", config.instructions)),
    ):
        if value is not None:
            params[name] = value
        else:
            pass
    return OmniRequest(inputs=None, params=params)


def create_realtime_deployment(
    client: Client, pipeline_config: PersonaPlexSessionPipelineConfig
) -> RealtimeDeployment:
    unit_ms = SAMPLES_PER_FRAME * MS_PER_SECOND // SAMPLE_RATE
    ports = SessionPorts(
        input=(AudioPort(PCM16, SAMPLE_RATE),),
        output=AudioPort(PCM16, SAMPLE_RATE),
        unit_ms=unit_ms,
        plugin_output=pipeline_config.plugin_output_ports(),
        answers_units=True,
    )

    def create_adapter() -> SessionBridge:
        return SessionBridge(
            client,
            ports,
            request_builder=lambda session: build_session_request(
                pipeline_config, session
            ),
            reply_format=ReplyFormat("{session}-o{open}", "{response}-message"),
        )

    return RealtimeDeployment(
        capabilities=Capabilities(
            input_sample_rate_hz=SAMPLE_RATE,
            output_sample_rate_hz=SAMPLE_RATE,
            output_modalities=("audio", "text"),
            native_unit_ms=unit_ms,
            tail_policy="pad",
            sampling_parameters=tuple(PersonaPlexSessionSampling.model_fields),
            voices=packaged_voices(resolve_model_path(pipeline_config.model_path)),
            plugin_output_ports=ports.plugin_output,
        ),
        adapter_factory=create_adapter,
        limits=runtime_limits_for_pipeline(pipeline_config),
        max_connections=pipeline_config.max_sessions,
    )


__all__ = ["build_session_request", "create_realtime_deployment"]
