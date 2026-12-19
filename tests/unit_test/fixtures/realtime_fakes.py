# SPDX-License-Identifier: Apache-2.0
"""Shared coordinator and adapter fakes for realtime session tests."""

from __future__ import annotations

import asyncio
from asyncio import sleep as real_sleep
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from sglang_omni.serve.realtime.output import (
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    ResponseStatus,
    TextDelta,
    TextFinished,
    UnitRead,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import InteractionAdapter, Unit

MODEL_NAME = "duplex-test"
SETTLE_ITERATIONS = 20


@dataclass(kw_only=True)
class FakeClock:
    now_seconds: float = 0.0
    sleepers: list[tuple[float, asyncio.Future[None]]] = field(default_factory=list)

    def monotonic(self) -> float:
        return self.now_seconds

    async def sleep(self, delay_seconds: float) -> None:
        if delay_seconds <= 0:
            await real_sleep(0)
        else:
            deadline_seconds = self.now_seconds + delay_seconds
            sleeper: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self.sleepers.append((deadline_seconds, sleeper))
            try:
                await sleeper
            finally:
                self.sleepers = [
                    (deadline_seconds, pending_sleeper)
                    for deadline_seconds, pending_sleeper in self.sleepers
                    if pending_sleeper is not sleeper
                ]

    async def advance(self, seconds: float) -> None:
        assert seconds >= 0
        self.now_seconds += seconds
        for deadline_seconds, sleeper in self.sleepers:
            if deadline_seconds <= self.now_seconds and not sleeper.done():
                sleeper.set_result(None)
            else:
                pass
        # note (Haiyang Luo): Let woken tasks run to their next await before the test asserts.
        for _ in range(SETTLE_ITERATIONS):
            await real_sleep(0)


class HealthCoordinator:
    def __init__(self, is_running: bool) -> None:
        self.is_running = is_running

    def health(self) -> dict[str, bool]:
        return {"running": self.is_running}


class QueuedOutputs:
    """What a test adapter made, in order, for the runtime's sender to take: called with an event as the old sink was, and marked when a unit's output is complete."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[tuple[OutputEvent, Unit | None]] = asyncio.Queue()

    async def __call__(self, event: OutputEvent, unit: Unit | None = None) -> None:
        self.queue.put_nowait((event, unit))

    def finish_unit(self, unit: Unit) -> None:
        self.queue.put_nowait((UnitRead(), unit))

    async def take(self) -> AsyncIterator[tuple[OutputEvent, Unit | None]]:
        while True:
            yield await self.queue.get()


@dataclass(kw_only=True)
class ScriptedAdapter(InteractionAdapter):
    """Records native units and emits a fixed reply while processing each one."""

    reply: list[OutputEvent] = field(default_factory=list)
    unconsumed_samples: int = 0
    is_holding_input: bool = False
    open_error: Exception | None = None
    is_holding_open: bool = False
    close_error: str | None = None
    should_stall_close: bool = False
    units: list[Unit] = field(default_factory=list)
    held_samples: int = 0
    output_sink: QueuedOutputs = field(default_factory=QueuedOutputs)
    is_closed: bool = False

    async def open(self, session_id: str, config: SessionConfiguration) -> None:
        if self.open_error is not None:
            raise self.open_error
        elif self.is_holding_open:
            await asyncio.Event().wait()
        else:
            self.is_closed = False

    def outputs(self) -> AsyncIterator[tuple[OutputEvent, Unit | None]]:
        return self.output_sink.take()

    async def process(self, unit: Unit) -> int | tuple[int, int]:
        self.units.append(unit)
        for event in self.reply:
            await self.output_sink(event, unit)
        self.output_sink.finish_unit(unit)
        if self.is_holding_input:
            self.held_samples += unit.real_samples
            return 0, 0
        else:
            return max(unit.real_samples - self.unconsumed_samples, 0)

    def end_response(self, status: ResponseStatus, reason: str) -> list[OutputEvent]:
        """The events that close the scripted reply when its script left it open."""
        started = [e for e in self.reply if isinstance(e, ResponseStarted)]
        if (
            not self.units
            or not started
            or any(isinstance(e, ResponseFinished) for e in self.reply)
        ):
            return []
        else:
            deltas = [e for e in self.reply if isinstance(e, TextDelta)]
            response_id = started[-1].response_id
            item_id = deltas[0].item_id if deltas else "item"
            text = "".join(delta.text for delta in deltas)
            return [
                TextFinished(response_id, item_id, text),
                ResponseFinished(response_id, item_id, text, False, status, reason),
            ]

    async def clear(self) -> int:
        held_samples, self.held_samples = self.held_samples, 0
        return held_samples

    async def close(self) -> None:
        self.is_closed = True
        if self.should_stall_close:
            await asyncio.Event().wait()
        elif self.close_error is not None:
            raise RuntimeError(self.close_error)
        else:
            pass
