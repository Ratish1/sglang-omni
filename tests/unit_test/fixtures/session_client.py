# SPDX-License-Identifier: Apache-2.0
"""A Session-API double for serving tests: it records what the server opens and appends, and the test pushes its outputs."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator

from sglang_omni.pipeline.sessions import end_input_waits
from sglang_omni.pipeline.types import SessionEndedError
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    ChunkPayload,
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    SessionObserver,
    TimedChunk,
)
from sglang_omni.proto.streams import (
    AUDIO,
    CONTROL,
    PCM16,
    PCM_F32,
    SESSION_CONTROL,
    AudioPort,
    SessionPorts,
)
from sglang_omni.serve.realtime.types import read_outputs


def start_sender(adapter, sink, wake: asyncio.Event) -> asyncio.Task[None]:
    """Take the adapter's output as the connection's sender does, giving each event and its unit to sink; wake is the wake the adapter was opened with."""

    async def send() -> None:
        async for event, unit in read_outputs(adapter, wake):
            await sink(event, unit)

    return asyncio.create_task(send())


class WakingQueue(asyncio.Queue):
    """A fake session's output, released at once: a put tells the observer its reader opened the session with, whose error fails the output, and sets the reader's wake."""

    wake: asyncio.Event | None = None
    observer: SessionObserver | None = None

    def put_nowait(self, item) -> None:
        if isinstance(item, OutputChunk) and self.observer is not None:
            try:
                released = self.observer.on_release(item)
            except Exception as error:
                released = [error]
        else:
            released = [item]
        for output in released:
            super().put_nowait(output)
        if self.observer is not None and not isinstance(item, OutputChunk):
            self.observer.on_end()
        else:
            pass
        if self.wake is not None:
            self.wake.set()
        else:
            pass


def queue_taker(queue: asyncio.Queue):
    """Take from a fake session's output as the coordinator's taker does: None when nothing waits, a queued error raised, and SessionEndedError from the None that ends the stream on."""
    is_ended = False

    def take():
        nonlocal is_ended
        if is_ended:
            raise SessionEndedError()
        else:
            pass
        try:
            output = queue.get_nowait()
        except asyncio.QueueEmpty:
            return None
        if output is None:
            is_ended = True
            raise SessionEndedError()
        elif isinstance(output, Exception):
            raise output
        else:
            return output

    return take


PORTS = SessionPorts(
    input=(AudioPort(PCM16, 16000),),
    output=AudioPort(PCM_F32, 24000),
    unit_ms=200,
    hot_settings=frozenset({"instructions", "sampling", "turn_detection"}),
    sampling_parameters=("temperature", "max_new_tokens_per_unit"),
    turn_detection_types=("server_vad",),
)


class FakeSessionClient:
    """Stands in for Client or the Coordinator; answer() is the outputs one append produces before its input_done."""

    def __init__(self, *, auto_done: bool = True) -> None:
        self.identity = SessionIdentity("session", 3)
        self.auto_done = auto_done
        self.opened: list[tuple[OmniRequest, SessionLimits | None, str | None]] = []
        self.appended: list[TimedChunk] = []
        # The ready timestamp and run id each append carried.
        self.ready_observations: list[tuple[int | None, str | None]] = []
        self.controlled: list[tuple[TimedChunk, list[str] | None, bool]] = []
        self.outputs: asyncio.Queue[OutputChunk | Exception | None] = WakingQueue()
        self.waiters: dict[int, asyncio.Future[None]] = {}
        self.notifies_output_control = False
        self.client_output_bytes: int | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.closed = threading.Event()

    async def open_session(
        self,
        request: OmniRequest,
        *,
        limits: SessionLimits | None = None,
        session_id: str | None = None,
        tentative_barge_in: bool = False,
        notifies_output_control: bool = False,
        client_output_bytes: int | None = None,
        output_wake: asyncio.Event | None = None,
        observer: SessionObserver | None = None,
    ) -> SessionIdentity:
        self.outputs.wake, self.outputs.observer = output_wake, observer
        self.notifies_output_control = notifies_output_control
        self.client_output_bytes = client_output_bytes
        self.loop = asyncio.get_running_loop()
        self.opened.append((request, limits, session_id))
        return self.identity

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        done: asyncio.Future[None] | None = None,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        assert session_identity == self.identity
        if done is not None:
            self.waiters[chunk.seq] = done
        else:
            pass
        self.appended.append(chunk)
        self.ready_observations.append((ready_timestamp_ns, ready_run_id))
        self.answer(chunk)
        if self.auto_done:
            self.done(chunk.seq)
        else:
            pass
        return chunk.seq

    def answer(self, chunk: TimedChunk) -> None:
        pass

    async def control_session(
        self,
        session_identity: SessionIdentity,
        event: TimedChunk,
        *,
        stages: list[str] | None = None,
        should_preempt: bool = False,
        is_ordered: bool = True,
    ) -> None:
        assert session_identity == self.identity
        self.controlled.append((event, stages, should_preempt))

    def notify_output_control(self, command: str, *, turn: int) -> None:
        """The Session paused, resumed or stopped the reply of turn: a notice in its output when the open asked for them."""
        if self.notifies_output_control:
            self.control(command, turn=turn)
        else:
            pass

    def session_output_taker(self, session_identity: SessionIdentity):
        assert session_identity == self.identity
        return queue_taker(self.outputs)

    async def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        while (output := await self.outputs.get()) is not None:
            if isinstance(output, Exception):
                raise output
            else:
                yield output

    async def close_session(self, session_identity: SessionIdentity) -> None:
        assert session_identity == self.identity
        self.closed.set()
        end_input_waits(self.waiters, None)
        self.outputs.put_nowait(None)

    def emit(
        self,
        modality: str,
        output_format: str | None,
        payload: ChunkPayload,
        *,
        input_seq: int = 0,
        turn: int | None = None,
    ) -> None:
        self.outputs.put_nowait(
            OutputChunk(
                self.identity,
                0,
                input_seq,
                modality,
                0,
                0,
                payload,
                output_format,
                turn=turn,
            )
        )

    def control(
        self, control_type: str, *, turn: int | None = None, **fields: object
    ) -> None:
        self.emit(CONTROL, SESSION_CONTROL, {"type": control_type, **fields}, turn=turn)

    def done(self, input_seq: int) -> None:
        """Put the input's input_done in the output and resolve the wait of its append in a later step of the loop, as the coordinator's pump does from its own task."""
        self.outputs.put_nowait(
            OutputChunk(
                self.identity, 0, input_seq, AUDIO, 0, 0, None, kind="input_done"
            )
        )
        waiter = self.waiters.pop(input_seq, None)
        if waiter is not None:
            asyncio.get_running_loop().call_soon(
                lambda: None if waiter.done() else waiter.set_result(None)
            )
        else:
            pass

    def fail(self, error: Exception) -> None:
        """Fail the output stream from a thread other than the server's loop."""
        assert self.loop is not None
        self.loop.call_soon_threadsafe(self.outputs.put_nowait, error)
