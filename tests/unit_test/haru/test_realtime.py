# SPDX-License-Identifier: Apache-2.0
"""Test Haru admission, first-frame output and audio input through realtime."""

import asyncio
from concurrent.futures import Future
from contextlib import aclosing
from types import SimpleNamespace

import numpy as np
import pytest

from sglang_omni.client.client import Client
from sglang_omni.models.haru.config import (
    INPUT_FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    HaruPipelineConfig,
    HaruSampling,
)
from sglang_omni.models.haru.realtime import (
    PORTS,
    build_session_request,
    create_realtime_deployment,
)
from sglang_omni.models.haru.runner import (
    HaruRequestData,
    HaruSessionAdapter,
    HaruSessionState,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.serve.realtime.control import Accepted, Drained, Updated
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
)
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.types import RuntimeLimits
from tests.unit_test.fixtures.session_client import FakeSessionClient

FRAME_PCM = bytes(2 * INPUT_FRAME_SAMPLES)
NATIVE_UNIT_SAMPLES = PORTS.unit_samples


class HaruSessionClient(FakeSessionClient):
    """A session whose output is what Haru's stage makes of each frame and each control."""

    def __init__(
        self, delayed_sequence: int | None = None, first_frame_text: str = "hello"
    ) -> None:
        super().__init__(auto_done=False)
        self.delayed_sequence = delayed_sequence
        self.first_frame_text = first_frame_text
        self.delayed_output = asyncio.Event()
        # A control waits for the frame in flight, as the Session orders it.
        self.frame_done = asyncio.Event()
        self.frame_done.set()
        self.stage = object.__new__(HaruSessionAdapter)
        self.stage.model = SimpleNamespace(
            config=SimpleNamespace(
                frame_samples=INPUT_FRAME_SAMPLES, sample_rate=SAMPLE_RATE_HZ
            )
        )
        self.stage.states = {
            self.identity: HaruSessionState(
                sampling=HaruPipelineConfig(model_path="Haru-4B").sampling,
                prompt=Future(),
                codec=None,
                generator=None,
                detokenizer=None,
                dry_state=None,
            )
        }
        self.stage.attach_output_stream(self.identity, self.send)

    async def open_session(
        self, request: OmniRequest, **options: object
    ) -> SessionIdentity:
        speak_first = request.params["speak_first"]
        self.stage.states[self.identity].sampling = HaruSampling(
            speak_first=speak_first
        )
        return await super().open_session(request, **options)

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        assert chunk.seq == len(self.appended)
        sequence = await super().append_session(session_identity, chunk)
        if sequence == self.delayed_sequence:
            self.frame_done.clear()
            self.delayed_output.set()
        else:
            self.done(sequence)
        return sequence

    def done(self, input_seq: int) -> None:
        super().done(input_seq)
        self.frame_done.set()

    def answer(self, chunk: TimedChunk) -> None:
        if chunk.payload or not chunk.eos:
            text = self.first_frame_text if chunk.seq == 0 else ""
            pcm = np.frombuffer(FRAME_PCM, dtype="<i2")
            state = self.stage.states[self.identity]
            state.send_first_frame()
            frame = object.__new__(HaruRequestData)
            frame.frames = state.voice_frame(text, pcm, 80.0)
            frame.ends_input = chunk.eos
            state.frame_index += 1
            for output in self.stage.flush(self.identity, frame):
                self.send(output)
        else:
            self.stage.finish_input(self.identity, None)

    async def control_session(
        self,
        session_identity: SessionIdentity,
        event: TimedChunk,
        *,
        stages: list[str] | None = None,
        should_preempt: bool = False,
        is_ordered: bool = True,
    ) -> None:
        assert not should_preempt
        await self.frame_done.wait()
        self.stage.control(self.identity, event)

    def send(self, chunk: TimedChunk) -> None:
        self.outputs.put_nowait(
            OutputChunk(
                self.identity,
                0,
                len(self.appended) - 1,
                chunk.modality,
                chunk.t_start_ms,
                chunk.duration_ms,
                chunk.payload,
                chunk.format,
                turn=chunk.turn,
            )
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("speak_first", [False, True])
async def test_prompt_is_prefilled_before_session_updated(speak_first: bool) -> None:
    coordinator = HaruSessionClient()
    deployment = create_realtime_deployment(
        Client(coordinator), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": speak_first}}},
                "initial_update",
            )
            assert isinstance((await anext(outputs)).event, Updated)
            assert coordinator.appended == [
                TimedChunk("audio", 0, 0, 0, b"", format="pcm16")
            ]
            if not speak_first:
                await runtime.append(FRAME_PCM, 0, None, "first_audio")
                assert isinstance((await anext(outputs)).event, Accepted)
            else:
                pass
            async with asyncio.timeout(5):
                first_frame = [await anext(outputs) for _ in range(3)]
            started, audio, transcript = [envelope.event for envelope in first_frame]
            assert isinstance(started, ResponseStarted)
            assert isinstance(audio, AudioDelta)
            assert isinstance(transcript, TextDelta) and transcript.text == "hello"
            answered_units = [
                envelope.unit and envelope.unit.index for envelope in first_frame
            ]
            if speak_first:
                assert answered_units == [None] * 3
                assert len(coordinator.appended) == 1
            else:
                assert answered_units == [0] * 3
                assert coordinator.appended[1].seq == 1
                assert coordinator.appended[1].payload == FRAME_PCM
    finally:
        await runtime.close("test_finished")


@pytest.mark.asyncio
@pytest.mark.parametrize("sent_event_count", [1, 3])
async def test_a_cancel_is_answered_without_waiting_for_another_frame(
    sent_event_count: int,
) -> None:
    """The cancelled response.done goes out at once, whether or not the model sends another frame; a cancel while frame zero was half sent ended nothing."""
    coordinator = HaruSessionClient()
    deployment = create_realtime_deployment(
        Client(coordinator), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with asyncio.timeout(5), aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": True}}}, "initial_update"
            )
            assert isinstance((await anext(outputs)).event, Updated)
            first_response = (await anext(outputs)).event
            assert isinstance(first_response, ResponseStarted)
            for _ in range(sent_event_count - 1):
                await anext(outputs)
            await runtime.cancel()
            while not isinstance(
                finished := (await anext(outputs)).event, ResponseFinished
            ):
                pass
            assert (finished.response_id, finished.status) == (
                first_response.response_id,
                "cancelled",
            )
    finally:
        await runtime.close("test_finished")


@pytest.mark.asyncio
@pytest.mark.parametrize("first_input", ["frame", "end"])
async def test_a_cancel_leaves_the_first_frame_that_waits_for_the_caller(
    first_input: str,
) -> None:
    deployment = create_realtime_deployment(
        Client(HaruSessionClient()), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with asyncio.timeout(5), aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": False}}}, "initial_update"
            )
            await runtime.cancel()
            if first_input == "frame":
                await runtime.append(FRAME_PCM, 0, None, "first_audio")
            else:
                pass
            await runtime.end("input_end")
            events = []
            while not isinstance(event := (await anext(outputs)).event, Drained):
                events.append(event)
            audio_count = sum(isinstance(event, AudioDelta) for event in events)
            frames_in_a_unit = NATIVE_UNIT_SAMPLES // INPUT_FRAME_SAMPLES
            assert audio_count == 1 + (
                frames_in_a_unit if first_input == "frame" else 0
            )
            (finished,) = [e for e in events if isinstance(e, ResponseFinished)]
            assert (finished.status, finished.text) == ("completed", "hello")
    finally:
        await runtime.close("test_finished")


@pytest.mark.asyncio
async def test_cancelling_an_in_flight_frame_only_ends_the_current_reply() -> None:
    coordinator = HaruSessionClient(delayed_sequence=1)
    deployment = create_realtime_deployment(
        Client(coordinator), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with asyncio.timeout(5), aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": True}}}, "initial_update"
            )
            assert isinstance((await anext(outputs)).event, Updated)
            first_response = (await anext(outputs)).event
            assert isinstance(first_response, ResponseStarted)
            assert isinstance((await anext(outputs)).event, AudioDelta)
            assert isinstance((await anext(outputs)).event, TextDelta)

            await runtime.append(FRAME_PCM, 0, None, "first_input")
            await coordinator.delayed_output.wait()
            cancel_started = asyncio.Event()

            async def cancel() -> None:
                cancel_started.set()
                await runtime.cancel()

            cancel_task = asyncio.create_task(cancel())
            await cancel_started.wait()
            assert not cancel_task.done()
            coordinator.done(1)
            await cancel_task
            await runtime.append(FRAME_PCM, 1, None, "second_input")
            seen = []
            while not (
                isinstance(event := (await anext(outputs)).event, AudioDelta)
                and event.response_id != first_response.response_id
            ):
                seen.append(event)
            (cancelled,) = [e for e in seen if isinstance(e, ResponseFinished)]
            (second_response,) = [e for e in seen if isinstance(e, ResponseStarted)]
            assert not any(isinstance(e, AudioDelta) for e in seen)
            assert cancelled.response_id == first_response.response_id
            assert (cancelled.status, cancelled.reason) == ("cancelled", "cancelled")
            assert seen.index(cancelled) < seen.index(second_response)
            assert second_response.response_id != first_response.response_id

            await runtime.end("input_end")
            completed = None
            while not isinstance((envelope := await anext(outputs)).event, Drained):
                if isinstance(envelope.event, ResponseFinished):
                    completed = envelope.event
                else:
                    pass
            assert completed is not None
            assert completed.response_id == second_response.response_id
            assert (completed.status, completed.reason) == ("completed", "stop")
            assert len(coordinator.opened) == 1
            assert [chunk.seq for chunk in coordinator.appended] == [0, 1, 2, 3]
    finally:
        await runtime.close("test_finished")


@pytest.mark.asyncio
async def test_a_response_past_the_default_text_limit_keeps_the_session_open() -> None:
    """Haru-122B can write text on every frame without going quiet, so the default limit closed the call."""
    text = "x" * (RuntimeLimits().max_history_chars + 1)
    coordinator = HaruSessionClient(first_frame_text=text)
    deployment = create_realtime_deployment(
        Client(coordinator), HaruPipelineConfig(model_path="Haru-4B")
    )
    runtime = SessionRuntime(
        "Haru-4B",
        deployment.capabilities,
        deployment.adapter_factory,
        deployment.limits,
    )
    try:
        async with asyncio.timeout(5), aclosing(runtime.outputs()) as outputs:
            await runtime.update(
                {"sglang": {"sampling": {"speak_first": True}}}, "initial_update"
            )
            assert isinstance((await anext(outputs)).event, Updated)
            assert isinstance((await anext(outputs)).event, ResponseStarted)
            assert isinstance((await anext(outputs)).event, AudioDelta)
            transcript = (await anext(outputs)).event
            assert isinstance(transcript, TextDelta) and transcript.text == text

            await runtime.append(FRAME_PCM, 0, None, "next_input")
            assert isinstance((await anext(outputs)).event, Accepted)
            assert isinstance((await anext(outputs)).event, AudioDelta)
    finally:
        await runtime.close("test_finished")


def test_a_session_request_always_carries_its_seed() -> None:
    pipeline_config = HaruPipelineConfig(model_path="Haru-4B")
    drawn = [
        build_session_request(pipeline_config, {}).params["seed"] for _ in range(2)
    ]
    chosen = build_session_request(
        pipeline_config, {"sglang": {"sampling": {"seed": 7}}}
    ).params["seed"]

    assert all(type(seed) is int and 0 <= seed < 2**63 for seed in drawn)
    assert drawn[0] != drawn[1]
    assert chosen == 7
