# SPDX-License-Identifier: Apache-2.0
"""Native PCM transcription through the shared realtime session protocol."""

from __future__ import annotations

from dataclasses import replace

from sglang_omni.client.client import Client
from sglang_omni.config.session_audio import (
    REALTIME_MAX_PENDING_CHUNKS,
    REALTIME_OPERATION_TIMEOUT_S,
)
from sglang_omni.models.nemotron3_5_asr.config import Nemotron3_5ASRPipelineConfig
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import SessionLimits
from sglang_omni.proto.streams import PCM16, AudioPort, SessionPorts
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import ReplyFormat
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.session_bridge import SessionBridge
from sglang_omni.serve.realtime.types import Capabilities

INPUT_SAMPLE_RATE_HZ = 16000


def build_session_request(config: SessionConfiguration) -> OmniRequest:
    if config.get("instructions"):
        raise ValueError("Nemotron ASR does not support instructions")
    else:
        return OmniRequest(inputs=None, params={"language": "auto"})


def create_realtime_deployment(
    client: Client,
    pipeline_config: Nemotron3_5ASRPipelineConfig,
    *,
    native_unit_ms: int = 20,
) -> RealtimeDeployment:
    # Only NPU's first window compiles TBE kernels; keep the other defaults.
    session_limits = (
        replace(
            SessionLimits(),
            operation_timeout_s=REALTIME_OPERATION_TIMEOUT_S,
            max_pending_chunks=REALTIME_MAX_PENDING_CHUNKS,
        )
        if current_platform.device_type == "npu"
        else SessionLimits()
    )
    ports = SessionPorts(
        input=(AudioPort(PCM16, INPUT_SAMPLE_RATE_HZ),),
        output=None,
        unit_ms=native_unit_ms,
        answers_units=True,
    )

    def create_adapter() -> SessionBridge:
        return SessionBridge(
            client,
            ports,
            limits=session_limits,
            request_builder=build_session_request,
            reply_format=ReplyFormat("asr_{session}_{open}", "{response}_text"),
        )

    return RealtimeDeployment(
        capabilities=Capabilities(native_unit_ms=native_unit_ms),
        adapter_factory=create_adapter,
        limits=runtime_limits_for_pipeline(pipeline_config),
        session_limits=session_limits,
        max_connections=64,
    )
