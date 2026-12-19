# SPDX-License-Identifier: Apache-2.0
"""VoiceChat events on the shared realtime protocol, with one continuous response."""

import asyncio
from functools import partial

from sglang_omni.client.client import Client
from sglang_omni.models.nemotron_voicechat.duplex_config import (
    NemotronVoiceChatDuplexPipelineConfig,
)
from sglang_omni.models.nemotron_voicechat.payload_types import (
    INPUT_SAMPLE_RATE,
    OUTPUT_SAMPLE_RATE,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import SessionLimits
from sglang_omni.proto.streams import PCM16, AudioPort, SessionPorts
from sglang_omni.serve.realtime.control import Closed, Drained, Failure
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import ReplyFormat
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.session_bridge import SessionBridge
from sglang_omni.serve.realtime.types import Capabilities, RuntimeLimits

UNIT_MS = 80
PORTS = SessionPorts(
    input=(AudioPort(PCM16, INPUT_SAMPLE_RATE),),
    output=AudioPort(PCM16, OUTPUT_SAMPLE_RATE),
    unit_ms=UNIT_MS,
    answers_units=True,
)


def build_session_request(config: SessionConfiguration) -> OmniRequest:
    if config.get("instructions"):
        raise ValueError("VoiceChat currently uses its checkpoint system prompt")
    else:
        return OmniRequest(inputs=None)


def deployment(
    client: Client,
    pipeline_config: NemotronVoiceChatDuplexPipelineConfig,
    *,
    session_limits: SessionLimits | None = None,
) -> RealtimeDeployment:
    """The serving layer passes the pipeline config; the Session shape comes from it through the coordinator."""
    limits = session_limits if session_limits is not None else SessionLimits()
    return RealtimeDeployment(
        Capabilities(
            interaction="native",
            input_sample_rate_hz=INPUT_SAMPLE_RATE,
            output_sample_rate_hz=OUTPUT_SAMPLE_RATE,
            output_modalities=("audio", "text"),
            native_unit_ms=UNIT_MS,
            tail_policy="pad",
        ),
        lambda: SessionBridge(
            client,
            PORTS,
            limits=limits,
            request_builder=build_session_request,
            reply_format=ReplyFormat(
                "{session}-o{open}-u{unit}", "{response}-item", has_audio=True
            ),
        ),
        limits=runtime_limits_for_pipeline(
            pipeline_config,
            RuntimeLimits(cleanup_timeout_s=limits.operation_timeout_s),
        ),
        session_limits=limits,
        max_connections=pipeline_config.max_sessions,
        warmup=partial(warm_up, client, pipeline_config),
    )


async def warm_up(
    client: Client,
    pipeline_config: NemotronVoiceChatDuplexPipelineConfig,
    timeout_s: float,
) -> None:
    """Run one silent session so the first conversation compiles no unit kernel."""
    warmup_deployment = deployment(
        client,
        pipeline_config,
        session_limits=SessionLimits(operation_timeout_s=timeout_s),
    )
    runtime = SessionRuntime(
        "nemotron-voicechat",
        warmup_deployment.capabilities,
        warmup_deployment.adapter_factory,
        warmup_deployment.limits,
    )

    async def drain(until: type[Drained] | type[Closed]) -> None:
        async for envelope in runtime.outputs():
            if isinstance(envelope.event, Failure):
                raise RuntimeError(envelope.event.message)
            elif isinstance(envelope.event, until):
                return
            else:
                pass

    drain_task = asyncio.create_task(drain(Drained))
    try:
        await runtime.update({"output_modalities": ["audio"]}, "warmup-configure")
        # note (Junnan Li): consecutive one-position units start their KV slots at an even and an odd pool offset, and SGLang compiles its Triton KV-slot writer once per pointer alignment.
        await runtime.append(
            bytes(warmup_deployment.capabilities.native_unit_bytes * 3),
            0,
            None,
            "warmup-audio",
        )
        await runtime.end("warmup-end")
        await drain_task
        await runtime.close("warmup_finished")
        # note (Junnan Li): close reports a failed session cleanup as a Failure event, not by raising.
        await drain(Closed)
    finally:
        await runtime.close("warmup_finished")
        drain_task.cancel()
        await asyncio.gather(drain_task, return_exceptions=True)
