# SPDX-License-Identifier: Apache-2.0
"""AmphionLive's speech is made beside its input, so a session places it, asks for results and tells the thinker of it after the fact."""

import asyncio
import base64
import io
import json
import shutil
import wave
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

import sglang_omni.models.amphionlive as amphionlive
from sglang_omni.client.client import Client
from sglang_omni.models.amphionlive.config import (
    TOOL_REJECTION_FORMAT,
    AmphionLive17BPipelineConfig,
)
from sglang_omni.models.amphionlive.frame_payloads import (
    AMPHIONLIVE_INSERT_FORMAT,
    AMPHIONLIVE_OUTPUT_FORMAT,
    FRAME_DURATION_MS,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    PCM16_BYTES_PER_SAMPLE,
)
from sglang_omni.models.amphionlive.realtime import (
    AmphionLiveRealtimeAdapter,
    create_realtime_deployment,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    FunctionCallFinished,
    OutputEvent,
)
from sglang_omni.serve.realtime.schema import AudioReference, SessionConfiguration
from sglang_omni.serve.realtime.types import ProtocolError, Unit

CONTRACT = Path(amphionlive.__file__).parent / "assets/frontend_contract_v5_1.json"
MANIFEST = {
    "model_type": "qwen3",
    "hidden_size": 8,
    "vocab_size": 8,
    "pad_id": 0,
    "im_start_id": 1,
    "im_end_id": 2,
    "tool_open_id": 3,
    "tool_close_id": 4,
}
SILENT_FRAME = {
    "frame_index": 0,
    "reply_id": None,
    "reply_started": False,
    "reply_text_delta": "",
    "reply_text": "",
    "reply_finished": False,
    "reply_done_reason": None,
    "previous_reply_finished": False,
    "previous_reply_text": "",
    "previous_reply_done_reason": None,
    "yield_fired": False,
    "tool_calls": [],
    "talker_speaking": False,
    "pcm_patches": [],
}
WEATHER_CALL = {"name": "delegate_task", "arguments": {"task": "the weather"}}


class ScriptedPipeline:
    """The input node answers every append at once; the speech node sends what the test makes it send."""

    def __init__(self) -> None:
        self.outputs: asyncio.Queue[OutputChunk] = asyncio.Queue()
        self.has_room = True
        self.speaking: tuple[bool, int | None] = (False, None)
        self.speaking_updates: list[tuple[bool, int | None]] = []
        self.speaking_at_input: dict[int, tuple[bool, int | None]] = {}

    async def open_session(
        self,
        request: OmniRequest,
        *,
        limits: SessionLimits | None,
        session_id: str,
        **options: bool,
    ) -> SessionIdentity:
        self.session_identity = SessionIdentity(session_id)
        return self.session_identity

    def put(
        self, seq: int, payload: dict | None, format: str, *, kind: str = "data"
    ) -> None:
        self.outputs.put_nowait(
            OutputChunk(
                self.session_identity,
                0,
                seq,
                "audio",
                seq * FRAME_DURATION_MS,
                FRAME_DURATION_MS,
                payload,
                format=format,
                kind=kind,
            )
        )

    async def append_session(
        self, session_identity: SessionIdentity, chunk: TimedChunk, **timing: object
    ) -> int:
        self.speaking_at_input[chunk.seq] = self.speaking
        if chunk.format == AMPHIONLIVE_INSERT_FORMAT and not self.has_room:
            self.put(chunk.seq, {"tool_output_rejected": True}, TOOL_REJECTION_FORMAT)
        else:
            pass
        self.put(chunk.seq, None, str(chunk.format), kind="input_done")
        return chunk.seq

    async def control_session(
        self, session_identity: SessionIdentity, event: TimedChunk, **options: object
    ) -> None:
        self.speaking = (event.payload["talker_speaking"], event.payload["reply_id"])
        self.speaking_updates.append(self.speaking)

    async def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        while True:
            yield await self.outputs.get()
            self.outputs.task_done()

    async def close_session(self, session_identity: SessionIdentity) -> None:
        pass

    async def speak(self, source_seq: int, **fields: object) -> None:
        """Send the speech made for the input source_seq and wait until the session took it."""
        frame = {**SILENT_FRAME, "source_seq": source_seq, **fields}
        self.put(source_seq, frame, AMPHIONLIVE_OUTPUT_FORMAT)
        await self.outputs.join()


class LiveSession:
    """An open session fed one 80 ms unit at a time, with the events it gave its client and their units."""

    def __init__(
        self, adapter: AmphionLiveRealtimeAdapter, pipeline: ScriptedPipeline
    ) -> None:
        self.adapter = adapter
        self.pipeline = pipeline
        self.next_unit = 0
        self.events: list[tuple[OutputEvent, int | None]] = []

    async def take(self, event: OutputEvent, unit: Unit | None = None) -> None:
        self.events.append((event, None if unit is None else unit.index))

    async def hear(self, unit_count: int = 1) -> None:
        for _ in range(unit_count):
            pcm = bytes(FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE)
            start_sample = self.next_unit * FRAME_SAMPLES
            await self.adapter.process(
                Unit(self.next_unit, start_sample, pcm, FRAME_SAMPLES)
            )
            self.next_unit += 1

    def spoken(self) -> list[tuple[bytes, int | None]]:
        return [
            (event.pcm, unit)
            for event, unit in self.events
            if isinstance(event, AudioDelta)
        ]

    def latest_call_id(self) -> str:
        return next(
            event.call_id
            for event, _ in reversed(self.events)
            if isinstance(event, FunctionCallFinished)
        )


def session_configuration() -> SessionConfiguration:
    clip = io.BytesIO()
    with wave.open(clip, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(PCM16_BYTES_PER_SAMPLE)
        writer.setframerate(INPUT_SAMPLE_RATE_HZ)
        writer.writeframes(b"\x00\x40\x00\xc0" * INPUT_SAMPLE_RATE_HZ)
    reference = AudioReference(
        media_type="audio/wav", data=base64.b64encode(clip.getvalue()).decode()
    )
    return {
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE_HZ}}
        },
        "sglang": {"reference_audio": reference},
    }


@asynccontextmanager
async def live_session(bundle: Path) -> AsyncIterator[LiveSession]:
    (bundle / "amphionlive.json").write_text(json.dumps(MANIFEST))
    shutil.copy(CONTRACT, bundle / "frontend_contract.json")
    pipeline = ScriptedPipeline()
    deployment = create_realtime_deployment(
        Client(pipeline), AmphionLive17BPipelineConfig(model_path=str(bundle))
    )
    session = LiveSession(deployment.adapter_factory(), pipeline)
    await session.adapter.open("live", session_configuration(), session.take)
    try:
        yield session
    finally:
        await session.adapter.close()


@pytest.mark.asyncio
async def test_speech_that_comes_after_its_unit_is_done_names_that_unit(tmp_path):
    async with live_session(tmp_path) as session:
        await session.hear()
        await session.pipeline.speak(0, tool_calls=[WEATHER_CALL])
        await session.adapter.answer_call(session.latest_call_id(), "18 degrees")
        await session.hear(3)

        await session.pipeline.speak(
            2, reply_started=True, reply_id=1, pcm_patches=[b"one"]
        )
        await session.pipeline.speak(4, reply_id=1, pcm_patches=[b"two"])

        assert session.spoken() == [(b"one", 1), (b"two", 3)]


@pytest.mark.asyncio
async def test_a_result_the_thinker_has_no_room_for_leaves_its_call_open(tmp_path):
    async with live_session(tmp_path) as session:
        await session.hear()
        await session.pipeline.speak(0, tool_calls=[WEATHER_CALL])
        call_id = session.latest_call_id()

        session.pipeline.has_room = False
        with pytest.raises(ProtocolError, match="exceeds remaining context"):
            await session.adapter.answer_call(call_id, "a long report")

        session.pipeline.has_room = True
        await session.adapter.answer_call(call_id, "18 degrees")
        with pytest.raises(ProtocolError, match="names no function call"):
            await session.adapter.answer_call(call_id, "18 degrees")


@pytest.mark.asyncio
async def test_the_thinker_hears_before_each_unit_what_changed_in_the_speech(tmp_path):
    async with live_session(tmp_path) as session:
        pipeline = session.pipeline
        await session.hear()
        await pipeline.speak(0, reply_id=1, talker_speaking=True)
        await pipeline.speak(0, reply_id=1)
        await session.hear()
        await pipeline.speak(1, reply_id=2, talker_speaking=True)
        await session.hear()
        await pipeline.speak(2, reply_id=2)
        await pipeline.speak(2, reply_id=3, talker_speaking=True)
        await session.hear(2)

        assert pipeline.speaking_at_input == {
            0: (False, None),
            1: (False, None),
            2: (True, 2),
            3: (True, 3),
            4: (True, 3),
        }
        assert pipeline.speaking_updates == [(True, 2), (True, 3)]
