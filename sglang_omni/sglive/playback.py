# SPDX-License-Identifier: Apache-2.0
"""What the client of a Session hears: its pacers, the output that needs no pacing and the responses held or cancelled on it."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field

from sglang_omni.pipeline.session_delivery import DeliveryPacer
from sglang_omni.pipeline.types import SessionOutputBudgetError
from sglang_omni.proto.session import (
    GRAPH_INPUT,
    OutputChunk,
    SessionLimits,
    TimedChunk,
    wire_size,
)
from sglang_omni.proto.streams import is_presentation_chunk, is_reply_report

# note (ratish): Pause, resume and stop notices a client has not taken; one more fails the session, since a client that reads nothing would hold them without end.
MAX_PENDING_NOTICES = 16


@dataclass(kw_only=True)
class Playback:
    """One pacer per node publishing audio, the published output of the other nodes in unpaced, and the active, held and cancelled responses; the client takes from them."""

    limits: SessionLimits
    unpaced: deque[tuple[OutputChunk, int, str]] = field(default_factory=deque)
    output_wake: asyncio.Event = field(default_factory=asyncio.Event)
    output_bytes: int = 0
    # The outputs a route's node handed over since the client's reader last took one; with no reader they reach limits.max_output_chunks.
    unread_outputs: int = 0
    pacers: dict[str, DeliveryPacer] = field(default_factory=dict)
    active_reply_turn: int | None = None
    active_reply_origin_group_id: int | None = None
    held_turn: int | None = None
    interrupted_output: dict[int, dict[str, float]] = field(default_factory=dict)
    # note (ratish): The pause, resume and stop notices the client has not taken, kept only when its open asked for them; they leave before any other output.
    notifies_output_control: bool = False
    notices: deque[OutputChunk] = field(default_factory=deque)
    is_closed: bool = False
    # note (ratish): A pacer cuts held audio at the horizon of its release, so it releases only when its queue changed or its first held output is due, which lets at least MIN_SLICE_MS more leave.
    changed_pacers: set[str] = field(default_factory=set)
    # The timer that sets output_wake when the first held output of a pacer may leave.
    timer: asyncio.TimerHandle | None = None

    def release_hold(self, turn: int | None) -> bool:
        if turn is not None and self.held_turn == turn:
            self.held_turn = None
            now = asyncio.get_running_loop().time()
            for pacer in self.pacers.values():
                pacer.resume(turn, now)
            self.changed_pacers.update(self.pacers)
            released = True
        else:
            released = False
        self.output_wake.set()
        return released

    def is_presentation_output(
        self,
        name: str,
        output: OutputChunk,
        turn: int,
    ) -> bool:
        return (
            name in self.pacers
            and output.turn == turn
            and is_presentation_chunk(output)
        )

    def is_presentation_interrupted(self, name: str, output: OutputChunk) -> bool:
        return (
            output.turn is not None
            and output.turn in self.interrupted_output
            and self.is_presentation_output(name, output, output.turn)
        )

    def fence_presentation(self, turn: int) -> None:
        snapshot = {
            name: pacer.delivered_ms(turn) for name, pacer in self.pacers.items()
        }
        # Delayed feedback must use this turn's count after the pacer advances.
        self.interrupted_output[turn] = snapshot
        for pacer in self.pacers.values():
            self.output_bytes -= pacer.purge(turn, presentation_only=True)
        self.changed_pacers.update(self.pacers)
        self.release_hold(turn)
        if self.active_reply_turn == turn:
            self.active_reply_turn = None
            self.active_reply_origin_group_id = None
        else:
            pass

    def end_active_response(self, output: OutputChunk) -> None:
        if self.active_reply_turn == output.turn:
            self.active_reply_turn = None
            self.active_reply_origin_group_id = None
        else:
            pass

    def hold(self, turn: int) -> None:
        self.held_turn = turn
        now = asyncio.get_running_loop().time()
        for pacer in self.pacers.values():
            pacer.pause(turn, now)
        self.changed_pacers.update(self.pacers)
        self.output_wake.set()

    def send_output_control(self, notice: OutputChunk) -> None:
        if not self.notifies_output_control:
            pass
        elif len(self.notices) >= MAX_PENDING_NOTICES:
            raise SessionOutputBudgetError("priority playback control budget exhausted")
        else:
            self.notices.append(notice)
            self.output_wake.set()

    def clear_turn(self, target: str, event: TimedChunk) -> None:
        self.output_bytes -= self.pacers[target].purge(event.turn)
        self.changed_pacers.add(target)

    def drop_held(self, target: str, turn: int | None) -> None:
        """Drop what the target's pacer holds of the turn for later; what is due stays, read or not."""
        pacer = self.pacers[target]
        due = [*pacer.unsent, *pacer.release(asyncio.get_running_loop().time())]
        pacer.unsent.clear()
        self.output_bytes -= pacer.purge(turn)
        pacer.unsent.extend(due)
        self.changed_pacers.add(target)

    def sent_ms(self, name: str, turn: int) -> float:
        snapshot = self.interrupted_output.get(turn)
        if snapshot is not None:
            audio_ms = snapshot[name]
        else:
            audio_ms = self.pacers[name].delivered_ms(turn)
        return audio_ms

    def stop_pacing(self) -> None:
        for pacer in self.pacers.values():
            pacer.end_input()
        self.changed_pacers.update(self.pacers)

    def sent(self, name: str, output: OutputChunk, size: int) -> None:
        self.output_bytes -= size
        if name in self.pacers:
            self.pacers[name].sent(output)
        else:
            pass

    def is_full(self) -> bool:
        """Whether unpaced holds max_output_chunks outputs; a bound of 0 sets none."""
        return 0 < self.limits.max_output_chunks <= len(self.unpaced)

    def take(self, now: float) -> tuple[OutputChunk, int, str] | None:
        """The next output for the client and its budgeted bytes and node: a notice first, then unpaced output, then what a pacer released, in node order; a pacer whose released output is all taken releases at now when its queue changed or its first held output is due; None when nothing may leave."""
        self.unread_outputs = 0
        if self.notices:
            return self.notices.popleft(), 0, GRAPH_INPUT
        else:
            pass
        # note (ratish): A paused reply's reports wait for its resume, as main's socket held them; the rest of unpaced passes them.
        if not self.unpaced:
            index = None
        elif self.held_turn is None:
            index = 0
        else:
            index = next(
                (
                    position
                    for position, (output, _, _) in enumerate(self.unpaced)
                    if not self.holds_report(output)
                ),
                None,
            )
        if index is not None:
            if self.is_full():
                # note (ratish): A router waiting for room in unpaced waits on the same wake.
                self.output_wake.set()
            else:
                pass
            taken = self.unpaced[index]
            del self.unpaced[index]
            return taken
        else:
            pass
        delays_s: list[float] = []
        for name, pacer in self.pacers.items():
            delay_s = (
                None
                if pacer.unsent or name in self.changed_pacers
                else pacer.delay_s(now)
            )
            if pacer.unsent or (delay_s is not None and delay_s > 0):
                pass
            elif delay_s == 0 or name in self.changed_pacers:
                self.changed_pacers.discard(name)
                pacer.unsent.extend(pacer.release(now))
                delay_s = None if pacer.unsent else pacer.delay_s(now)
            else:
                pass
            if pacer.unsent:
                output, size = pacer.unsent.popleft()
                return output, size, name
            elif delay_s is not None:
                delays_s.append(delay_s)
            else:
                pass
        self.wake_after(now, delays_s)
        return None

    def holds_report(self, output: OutputChunk) -> bool:
        return (
            self.held_turn is not None
            and output.turn == self.held_turn
            and is_reply_report(output)
        )

    def arm_wake(self, now: float) -> None:
        """Set output_wake when the first held output of a pacer may leave."""
        self.wake_after(
            now,
            [
                delay_s
                for delay_s in (pacer.delay_s(now) for pacer in self.pacers.values())
                if delay_s is not None
            ],
        )

    def wake_after(self, now: float, delays_s: list[float]) -> None:
        """Set output_wake after the least of delays_s; a timer already armed to fire no later stays."""
        if not delays_s:
            pass
        elif self.timer is not None and self.timer.when() <= now + min(delays_s):
            pass
        else:
            if self.timer is not None:
                self.timer.cancel()
            else:
                pass
            self.timer = asyncio.get_running_loop().call_at(
                now + min(delays_s), self.fire_timer
            )

    def fire_timer(self) -> None:
        self.timer = None
        self.output_wake.set()

    async def wait(self) -> None:
        """Return at the wake, or once the first held output of a pacer may leave."""
        if self.output_wake.is_set():
            pass
        else:
            self.arm_wake(asyncio.get_running_loop().time())
        await self.output_wake.wait()
        self.output_wake.clear()

    def close(self) -> None:
        # Note (Junnan Li): Close fences output like a route close; queued data is dropped.
        self.unpaced.clear()
        for pacer in self.pacers.values():
            pacer.clear()
        self.held_turn = None
        self.notices.clear()
        self.output_bytes = 0
        self.is_closed = True
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        else:
            pass
        self.output_wake.set()

    def offer(
        self,
        name: str,
        output: OutputChunk,
        pacer: DeliveryPacer,
        size: int,
    ) -> None:
        self.reserve_graph_output(name, size)
        self.output_bytes -= pacer.offer(output, size)
        self.changed_pacers.add(name)

    def put_input_done(
        self,
        name: str,
        chunk: TimedChunk,
        output: OutputChunk,
    ) -> None:
        if self.is_full():
            raise SessionOutputBudgetError(
                f"graph node {name!r} confirmed input seq {chunk.seq} while "
                "max_output_chunks outputs wait for the client"
            )
        else:
            size = wire_size(output.to_dict())
            self.reserve_graph_output(name, size)
            self.unpaced.append((output, size, name))
            self.output_wake.set()

    def reserve_graph_output(self, name: str, size: int) -> None:
        """Count an output of size bytes against max_output_bytes until the client takes it; over the budget fails the graph."""
        if self.output_bytes + size > self.limits.max_output_bytes:
            raise SessionOutputBudgetError(
                f"output of graph node {name!r} exceeds max_output_bytes "
                f"{self.limits.max_output_bytes}; the client is not reading"
            )
        else:
            self.output_bytes += size
