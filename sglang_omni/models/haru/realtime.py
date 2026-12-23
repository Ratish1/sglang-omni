# SPDX-License-Identifier: Apache-2.0
"""Expose Haru frames through the shared realtime session protocol."""

import asyncio
import base64
import io
import secrets
import sys
import wave
from functools import partial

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
    ReplyFormat,
    TurnFailure,
    UnitRead,
)
from sglang_omni.serve.realtime.schema import AudioReference, SessionConfiguration
from sglang_omni.serve.realtime.session_bridge import SessionBridge
from sglang_omni.serve.realtime.types import (
    MAX_BUFFERED_INPUT_S,
    PCM16_BYTES_PER_SAMPLE,
    Capabilities,
    RuntimeLimits,
    Unit,
    read_outputs,
)

# Note (Junnan Li): The widest seed HaruSampling accepts.
SEED_BITS = 63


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
    """Haru speaks its first frame from the prompt, before any caller audio, and a cancel ends the reply here, the model having no stop."""

    def __init__(
        self,
        client: Client,
        pipeline_config: HaruPipelineConfig,
        *,
        session_limits: SessionLimits | None = None,
    ) -> None:
        self.publish_first_frame = pipeline_config.sampling.speak_first
        # Frame zero while it waits for the first caller unit, whose output it is unless the model speaks first.
        self.first_frame: list[OutputChunk] = []
        super().__init__(
            client,
            PORTS,
            limits=session_limits,
            request_builder=partial(build_session_request, pipeline_config),
            reply_format=ReplyFormat(
                "{session}-o{open}-r{reply}", "{response}-message"
            ),
        )

    async def open(
        self, session_id: str, config: SessionConfiguration, wake: asyncio.Event
    ) -> None:
        self.publish_first_frame = (
            config.get("sglang", {})
            .get("sampling", {})
            .get("speak_first", self.publish_first_frame)
        )
        await super().open(session_id, config, wake)
        # Note (wbn): Frame zero comes from prompt prefill, before any caller samples.
        await super().process(Unit(index=0, start_sample=0, pcm=b"", real_samples=0))
        # Its input is this adapter's own, so its output answers no unit of the caller.
        self.units.clear()

    def on_release(self, output: OutputChunk) -> list[OutputChunk]:
        if output.input_seq != 0:
            return super().on_release(output)
        elif output.kind == "input_done":
            return []
        elif self.publish_first_frame:
            return super().on_release(output)
        else:
            self.first_frame.append(output)
            return []

    def take_output(self) -> tuple[OutputEvent, Unit | None] | None:
        produced = super().take_output()
        if (
            produced is not None
            and isinstance(produced[0], UnitRead)
            and produced[1] is not None
            and produced[1].eos
            and self.response.response_id is not None
        ):
            # The model's stream has no end of its own, so the reply open at the input's end ends here.
            unit = produced[1]
            finished = [
                (event, unit) for event in self.response.finish("completed", "stop")
            ]
            self.ready_outputs.extendleft(reversed([*finished, produced]))
            return self.ready_outputs.popleft()
        else:
            return produced

    async def process(self, unit: Unit) -> int:
        if self.first_frame:
            self.ready_outputs.extend(
                (event, unit)
                for output in self.first_frame
                for event in self.project(output)
            )
            self.first_frame.clear()
            assert self.wake is not None
            self.wake.set()
        else:
            pass
        return await super().process(unit)

    async def cancel(self) -> None:
        """The reply ends after the frames the model produced before the cancel, which stay in it; while frame zero waits for the caller there is none to end."""
        if self.first_frame:
            return
        else:
            pass
        produced: list[tuple[OutputEvent, Unit | None]] = []
        while (output := self.take_output()) is not None:
            produced.append(output)
        if self.response.response_id is not None:
            produced.extend(
                (event, None)
                for event in self.response.finish("cancelled", "cancelled")
            )
        else:
            pass
        self.ready_outputs.extend(produced)
        assert self.wake is not None
        self.wake.set()


async def warm_up(
    client: Client, pipeline_config: HaruPipelineConfig, timeout_seconds: float
) -> None:
    """Step every frame batch size up to max_sessions, and prompts beside the frames of open conversations, before admission."""
    max_sessions = pipeline_config.max_sessions

    async def read_output(adapter: HaruRealtimeAdapter, wake: asyncio.Event) -> None:
        async for event, _ in read_outputs(adapter, wake):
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
    readers: list[asyncio.Task[None]] = []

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
            wake = asyncio.Event()
            await adapter.open(f"haru-warmup-{index}", session, wake)
            readers.append(asyncio.create_task(read_output(adapter, wake)))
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
        await asyncio.gather(*readers)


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
