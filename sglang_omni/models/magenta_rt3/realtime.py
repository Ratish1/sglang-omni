# SPDX-License-Identifier: Apache-2.0
"""Serves Magenta RealTime 3 over /v1/realtime: live audio in, accompaniment out on every 40 ms frame."""

from __future__ import annotations

import asyncio
from functools import partial

from sglang_omni.client.client import Client
from sglang_omni.models.magenta_rt3.components.spectrostream import (
    AUDIO_CHANNELS,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
)
from sglang_omni.models.magenta_rt3.config import (
    FRAMES_PER_UNIT,
    INGEST_STAGE,
    MagentaRT3SessionPipelineConfig,
)
from sglang_omni.models.magenta_rt3.session_hooks import (
    APPLY_FROM_SAMPLE,
    session_control_request,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk, SessionLimits, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO_FORMATS,
    CONFIGURE,
    CONTROL,
    PCM16,
    SESSION_CONTROL,
    AudioPort,
    SessionPorts,
)
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import ReplyFormat, TurnFailure
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.session_bridge import SessionBridge
from sglang_omni.serve.realtime.types import (
    MAX_BUFFERED_INPUT_S,
    MS_PER_SECOND,
    PCM16_BYTES_PER_SAMPLE,
    Capabilities,
    ProtocolError,
    RuntimeLimits,
    Unit,
    read_outputs,
)

SAMPLING_PARAMETERS = ("temperature", "top_k", "seed", "magenta_rt3")
UNIT_SAMPLES = FRAMES_PER_UNIT * SAMPLES_PER_FRAME
# Note (Junnan Li): The warm-up steps each stream past its first frame, which yields silence without a model step.
WARMUP_UNITS_PER_STREAM = 2


def session_params(session: SessionConfiguration) -> dict[str, object]:
    """The session fields the stream's controls come from, checked against the model's ranges."""
    params: dict[str, object] = {
        "sampling": session.get("sglang", {}).get("sampling", {}),
        "instructions": session.get("instructions"),
    }
    try:
        session_control_request(params)
    except ValueError as exc:
        raise ProtocolError(
            "invalid_request", str(exc), "session.sglang.sampling"
        ) from exc
    return params


def check_style_sources(
    session: SessionConfiguration, params: dict[str, object]
) -> None:
    reference_audio = session.get("sglang", {}).get("reference_audio")
    model_controls = params["sampling"].get("magenta_rt3", {})
    if reference_audio is not None and "style_tokens" in model_controls:
        raise ProtocolError(
            "invalid_request",
            "set style_tokens or style prompts, not both",
            "session.sglang.reference_audio",
        )
    else:
        pass


PORTS = SessionPorts(
    input=(AudioPort(PCM16, SAMPLE_RATE_HZ),),
    output=AudioPort(PCM16, SAMPLE_RATE_HZ),
    unit_ms=UNIT_SAMPLES * MS_PER_SECOND // SAMPLE_RATE_HZ,
    answers_units=True,
)


class MagentaRT3RealtimeAdapter(SessionBridge):
    """Sends hot updates to the ingest stage, which applies each from the first unit received after it."""

    def __init__(
        self, client: Client, *, session_limits: SessionLimits | None = None
    ) -> None:
        self.style_params: dict[str, object] | None = None
        super().__init__(
            client,
            PORTS,
            limits=session_limits,
            request_builder=self.build_session_request,
            reply_format=ReplyFormat(
                "{session}-o{open}",
                "{response}-message",
                has_text=False,
                has_audio=True,
            ),
        )

    def on_release(self, output: OutputChunk) -> list[OutputChunk]:
        """A frame with no samples sends no delta."""
        if (
            output.kind == "data"
            and output.format in AUDIO_FORMATS
            and not output.payload
        ):
            return []
        else:
            return [output]

    def build_session_request(self, session: SessionConfiguration) -> OmniRequest:
        """The session's controls and output channel count, plus its reference audio as an audio style prompt."""
        self.style_params = session_params(session)
        # Note (Junnan Li): Fixed at admission, so it rides on the open request and never in the controls a hot update compares.
        request_params = {
            **self.style_params,
            "output_channels": session["audio"]["output"]["format"].get("channels", 1),
        }
        check_style_sources(session, self.style_params)
        reference_audio = session.get("sglang", {}).get("reference_audio")
        if reference_audio is None:
            return OmniRequest(inputs=None, params=request_params)
        else:
            return OmniRequest(
                inputs=None,
                params={**request_params, "style_audio": reference_audio.data},
            )

    async def update_at_input(
        self, config: SessionConfiguration, accepted_samples: int
    ) -> bool:
        """Sends a changed configuration to ingest, applied from the first unit with input received after it.

        Audio the runtime accepted before the update may still wait in its
        buffer, so the control names the unit it starts at.
        """
        assert self.session_identity is not None
        params = session_params(config)
        check_style_sources(config, params)
        if params != self.style_params:
            await self.client.control_session(
                self.session_identity,
                TimedChunk(
                    CONTROL,
                    0,
                    0,
                    0,
                    {
                        "type": CONFIGURE,
                        **params,
                        APPLY_FROM_SAMPLE: accepted_samples
                        // UNIT_SAMPLES
                        * UNIT_SAMPLES,
                    },
                    format=SESSION_CONTROL,
                ),
                stages=[INGEST_STAGE],
            )
            self.style_params = params
        else:
            pass
        return False


async def warm_up(
    client: Client,
    pipeline_config: MagentaRT3SessionPipelineConfig,
    timeout_seconds: float,
) -> None:
    """Open max_sessions sessions and step every batch size up to it before admission."""
    max_sessions = pipeline_config.max_sessions

    async def read_output(
        adapter: MagentaRT3RealtimeAdapter, wake: asyncio.Event
    ) -> None:
        async for event, _ in read_outputs(adapter, wake):
            if isinstance(event, TurnFailure):
                raise RuntimeError(event.message)
            else:
                pass

    session: SessionConfiguration = {
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ}},
            "output": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ}},
        }
    }
    pcm = bytes(UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE)
    adapters = [
        MagentaRT3RealtimeAdapter(
            client, session_limits=SessionLimits(operation_timeout_s=timeout_seconds)
        )
        for _ in range(max_sessions)
    ]
    unit_counts = [0] * max_sessions
    readers: list[asyncio.Task[None]] = []

    async def step_unit(index: int) -> None:
        unit_index = unit_counts[index]
        unit_counts[index] += 1
        await adapters[index].process(
            Unit(
                index=unit_index,
                start_sample=unit_index * UNIT_SAMPLES,
                pcm=pcm,
                real_samples=UNIT_SAMPLES,
            )
        )

    try:
        for index, adapter in enumerate(adapters):
            wake = asyncio.Event()
            await adapter.open(f"magenta-rt3-warmup-{index}", session, wake)
            readers.append(asyncio.create_task(read_output(adapter, wake)))
        for batch_size in range(1, max_sessions + 1):
            for _ in range(WARMUP_UNITS_PER_STREAM):
                await asyncio.gather(*(step_unit(index) for index in range(batch_size)))
    finally:
        for adapter in adapters:
            await adapter.close()
        await asyncio.gather(*readers)


def create_realtime_deployment(
    client: Client, pipeline_config: MagentaRT3SessionPipelineConfig
) -> RealtimeDeployment:
    return RealtimeDeployment(
        capabilities=Capabilities(
            input_sample_rate_hz=SAMPLE_RATE_HZ,
            output_sample_rate_hz=SAMPLE_RATE_HZ,
            output_modalities=("audio",),
            native_unit_ms=PORTS.unit_ms,
            tail_policy="pad",
            sampling_parameters=SAMPLING_PARAMETERS,
            supports_sampling_updates=True,
            supports_instruction_updates=True,
            supports_reference_audio=True,
            input_channels=(1, AUDIO_CHANNELS),
            output_channels=(1, AUDIO_CHANNELS),
        ),
        adapter_factory=partial(MagentaRT3RealtimeAdapter, client),
        limits=runtime_limits_for_pipeline(
            pipeline_config,
            RuntimeLimits(
                max_input_bytes=MAX_BUFFERED_INPUT_S
                * SAMPLE_RATE_HZ
                * AUDIO_CHANNELS
                * PCM16_BYTES_PER_SAMPLE
            ),
        ),
        max_connections=pipeline_config.max_sessions,
        warmup=partial(warm_up, client, pipeline_config),
    )


__all__ = [
    "MagentaRT3RealtimeAdapter",
    "create_realtime_deployment",
    "session_params",
]
