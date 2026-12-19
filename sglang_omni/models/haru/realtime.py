# SPDX-License-Identifier: Apache-2.0
"""Expose Haru frames through the shared realtime session protocol."""

import asyncio
import base64
import io
import secrets
import sys
import wave
from collections.abc import AsyncIterator
from functools import partial

import numpy as np

from sglang_omni.client.client import Client
from sglang_omni.models.haru.config import (
    INPUT_FRAME_SAMPLES,
    NATIVE_UNIT_MILLISECONDS,
    SAMPLE_RATE_HZ,
    HaruPipelineConfig,
    HaruSampling,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk, SessionLimits
from sglang_omni.proto.streams import PCM16, AudioPort, SessionPorts
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    OutputEvent,
    ResponseStatus,
    TurnFailure,
    UnitRead,
)
from sglang_omni.serve.realtime.schema import AudioReference, SessionConfiguration
from sglang_omni.serve.realtime.session_bridge import SessionBridge
from sglang_omni.serve.realtime.types import (
    MAX_BUFFERED_INPUT_S,
    PCM16_BYTES_PER_SAMPLE,
    Capabilities,
    OutputSink,
    RuntimeLimits,
    Unit,
)

# Note (Junnan Li): The widest seed HaruSampling accepts.
SEED_BITS = 63
# note (Haoling Pu): Haru's text runs ahead of its speech, so a response ends on 2 s of quiet output audio, not on PAD tokens.
TURN_END_QUIET_FRAMES = 15
# note (Haoling Pu): Measured on Haru-4B: listening frames have RMS p99 13-24 and speech frames a median of 1,300 or more; every threshold from 75 to 400 ends the same responses.
QUIET_FRAME_RMS = 100


def build_session_request(
    pipeline_config: HaruPipelineConfig, session_config: SessionConfiguration
) -> OmniRequest:
    extension = session_config.get("sglang", {})
    sampling = HaruSampling.model_validate(
        {
            **pipeline_config.sampling.model_dump(),
            **extension.get("sampling", {}),
        }
    )
    if sampling.seed is None:
        # Note (Junnan Li): Chosen before the request is broadcast, so every tensor-parallel rank draws the same noise.
        sampling.seed = secrets.randbits(SEED_BITS)
    else:
        pass
    params: dict[str, object] = {
        **sampling.model_dump(),
        "instructions": session_config.get(
            "instructions", pipeline_config.instructions
        ),
    }
    reference_audio = extension.get("reference_audio")
    tts_reference_audio = extension.get("tts_reference_audio")
    if reference_audio is not None and tts_reference_audio is not None:
        raise ValueError("Haru has one voice reference per session")
    else:
        reference_audio = reference_audio or tts_reference_audio
    if reference_audio is not None:
        params["reference_audio"] = reference_audio.data
    else:
        pass
    return OmniRequest(inputs=None, params=params)


PORTS = SessionPorts(
    input=(AudioPort(PCM16, SAMPLE_RATE_HZ),),
    output=AudioPort(PCM16, SAMPLE_RATE_HZ),
    unit_ms=NATIVE_UNIT_MILLISECONDS,
    answers_units=True,
)


class HaruRealtimeAdapter(SessionBridge):
    """Haru speaks its first frame from the prompt, before any caller audio; its stream never stops, so a reply ends at a pause, and a cancel ends the reply here, the model having no stop."""

    def __init__(
        self,
        client: Client,
        pipeline_config: HaruPipelineConfig,
        *,
        session_limits: SessionLimits | None = None,
    ) -> None:
        self.publish_first_frame = pipeline_config.sampling.speak_first
        self.initial_events: list[OutputEvent] = []
        self.response_lock = asyncio.Lock()
        self.has_spoken = False
        self.quiet_frames = 0
        super().__init__(
            client,
            PORTS,
            limits=session_limits,
            request_builder=partial(build_session_request, pipeline_config),
        )

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        self.publish_first_frame = (
            config.get("sglang", {})
            .get("sampling", {})
            .get("speak_first", self.publish_first_frame)
        )
        await super().open(session_id, config, emit)
        # Note (wbn): Frame zero comes from prompt prefill, before any caller samples.
        await super().process(Unit(index=0, start_sample=0, pcm=b"", real_samples=0))
        self.output_stream = super().outputs()
        async for event, _ in self.output_stream:
            if isinstance(event, UnitRead):
                break
            else:
                self.initial_events.append(event)

    def outputs(self) -> AsyncIterator[tuple[OutputEvent, Unit | None]]:
        """The stream that open read frame zero from."""
        return self.output_stream

    def startup_output(self) -> tuple[OutputEvent, ...]:
        if self.publish_first_frame:
            events = tuple(self.initial_events)
            self.initial_events.clear()
            return events
        else:
            return ()

    async def process(self, unit: Unit) -> int:
        assert self.output_sink is not None
        async with self.response_lock:
            for event in self.initial_events:
                await self.output_sink(event, unit)
            self.initial_events.clear()
            return await super().process(unit)

    def on_voice_unit(self, output: OutputChunk) -> list[OutputEvent]:
        events = super().on_voice_unit(output)
        pcm = output.payload["pcm"]
        if not events:
            return events
        elif output.payload["text"]:
            self.has_spoken = True
            self.quiet_frames = 0
        elif (
            pcm
            and float(
                np.sqrt(
                    np.mean(
                        np.square(np.frombuffer(pcm, dtype="<i2").astype(np.float32))
                    )
                )
            )
            >= QUIET_FRAME_RMS
        ):
            self.quiet_frames = 0
        elif self.has_spoken:
            self.quiet_frames += 1
        else:
            pass
        if self.quiet_frames == TURN_END_QUIET_FRAMES:
            # note (Haoling Pu): The audio stream goes on in the next response, so the pause reason tells a client to keep playing what it has buffered.
            events.extend(self.finish_reply("completed", "pause"))
        else:
            pass
        return events

    def finish_reply(self, status: ResponseStatus, reason: str) -> list[OutputEvent]:
        self.has_spoken = False
        self.quiet_frames = 0
        if self.response.response_id is None:
            return []
        else:
            return self.response.finish(status, reason)

    async def cancel(self) -> None:
        assert self.output_sink is not None
        async with self.response_lock:
            if self.initial_events:
                return
            else:
                for event in self.finish_reply("cancelled", "cancelled"):
                    await self.output_sink(event)


async def warm_up(
    client: Client, pipeline_config: HaruPipelineConfig, timeout_seconds: float
) -> None:
    """Step every frame batch size up to max_sessions, and prompts beside the frames of open conversations, before admission."""
    max_sessions = pipeline_config.max_sessions

    async def discard_output(event: OutputEvent, unit: Unit | None = None) -> None:
        if isinstance(event, TurnFailure):
            raise RuntimeError(event.message)
        else:
            pass

    # Note (Junnan Li): One second of a full-band tone. Silence is trimmed off a voice reference, which would leave the prompt no reference to encode.
    reference = io.BytesIO()
    with wave.open(reference, "wb") as reference_wav:
        reference_wav.setnchannels(1)
        reference_wav.setsampwidth(PCM16_BYTES_PER_SAMPLE)
        reference_wav.setframerate(SAMPLE_RATE_HZ)
        reference_wav.writeframes(b"\x00\x40\x00\xc0" * (SAMPLE_RATE_HZ // 2))
    session: SessionConfiguration = {
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ}}},
        "sglang": {
            "reference_audio": AudioReference(
                media_type="audio/wav",
                data=base64.b64encode(reference.getvalue()).decode(),
            )
        },
    }
    pcm = bytes(INPUT_FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE)
    adapters = [
        HaruRealtimeAdapter(
            client,
            pipeline_config,
            session_limits=SessionLimits(operation_timeout_s=timeout_seconds),
        )
        for _ in range(max_sessions)
    ]
    frame_counts = [0] * max_sessions
    joined: list[asyncio.Task[None]] = []

    async def step_frame(index: int) -> None:
        frame_index = frame_counts[index]
        frame_counts[index] += 1
        await adapters[index].process(
            Unit(
                index=frame_index,
                start_sample=frame_index * INPUT_FRAME_SAMPLES,
                pcm=pcm,
                real_samples=INPUT_FRAME_SAMPLES,
            )
        )

    async def step_until_all_joined(index: int) -> None:
        while len(joined) < max_sessions:
            await step_frame(index)

    try:
        for index, adapter in enumerate(adapters):
            await adapter.open(f"haru-warmup-{index}", session, discard_output)
            joined.append(asyncio.create_task(step_until_all_joined(index)))
        await asyncio.gather(*joined)
        for batch_size in range(1, max_sessions + 1):
            await asyncio.gather(*(step_frame(index) for index in range(batch_size)))
    finally:
        for conversation in joined:
            conversation.cancel()
        await asyncio.gather(*joined, return_exceptions=True)
        for adapter in adapters:
            await adapter.close()


def create_realtime_deployment(
    client: Client, pipeline_config: HaruPipelineConfig
) -> RealtimeDeployment:
    return RealtimeDeployment(
        capabilities=Capabilities(
            input_sample_rate_hz=SAMPLE_RATE_HZ,
            output_sample_rate_hz=SAMPLE_RATE_HZ,
            native_input_frame_samples=INPUT_FRAME_SAMPLES,
            native_unit_ms=NATIVE_UNIT_MILLISECONDS,
            tail_policy="pad",
            output_modalities=("audio", "text"),
            max_granted_modalities=2,
            sampling_parameters=tuple(HaruSampling.model_fields),
            supports_reference_audio=True,
            supports_cancel=True,
        ),
        adapter_factory=partial(HaruRealtimeAdapter, client, pipeline_config),
        limits=runtime_limits_for_pipeline(
            pipeline_config,
            RuntimeLimits(
                max_input_bytes=MAX_BUFFERED_INPUT_S
                * SAMPLE_RATE_HZ
                * PCM16_BYTES_PER_SAMPLE,
                # note (Haoling Pu): Haru-122B can write text on every frame for tens of minutes without going quiet, so a response's text has no cap of its own; at one text token per frame, the context length bounds it.
                max_history_chars=sys.maxsize,
            ),
        ),
        max_connections=pipeline_config.max_sessions,
        warmup=partial(warm_up, client, pipeline_config),
    )
