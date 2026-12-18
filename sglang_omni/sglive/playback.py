# SPDX-License-Identifier: Apache-2.0
"""What the client of a Session hears: its queue, the pacers and the responses held or cancelled on it."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from sglang_omni.pipeline.session_delivery import DeliveryPacer
from sglang_omni.pipeline.types import SessionOutputBudgetError
from sglang_omni.proto.session import OutputChunk, SessionLimits, TimedChunk, wire_size
from sglang_omni.proto.streams import control_type, is_presentation_chunk

OutputControlSink = Callable[[TimedChunk], None]


@dataclass(kw_only=True)
class Playback:
    """The client queue of one Session, one pacer per node publishing audio, and the active, held and cancelled responses."""

    limits: SessionLimits
    outputs: asyncio.Queue[tuple[OutputChunk, int, str] | None]
    retained_outputs: deque[tuple[OutputChunk, int, str]] = field(default_factory=deque)
    pending_terminals: dict[str, tuple[int | None, asyncio.Future[bool]]] = field(
        default_factory=dict
    )
    output_wake: asyncio.Event = field(default_factory=asyncio.Event)
    output_bytes: int = 0
    pacers: dict[str, DeliveryPacer] = field(default_factory=dict)
    active_reply_turn: int | None = None
    active_reply_origin_group_id: int | None = None
    held_turn: int | None = None
    interrupted_output: dict[int, dict[str, float]] = field(default_factory=dict)
    output_control_sink: OutputControlSink | None = None

    def release_hold(self, turn: int | None) -> bool:
        if turn is not None and self.held_turn == turn:
            self.held_turn = None
            now = asyncio.get_running_loop().time()
            for pacer in self.pacers.values():
                pacer.resume(turn, now)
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

    def filter_presentation_outputs(self, turn: int, *, retain: bool) -> None:
        retained: deque[tuple[OutputChunk, int, str]] = deque()
        while self.retained_outputs:
            item = self.retained_outputs.popleft()
            output, size, name = item
            if self.is_presentation_output(name, output, turn):
                if retain:
                    retained.append(item)
                else:
                    self.output_bytes -= size
                    self.resolve_terminal_handoff(name, turn, False)
            else:
                retained.append(item)
        kept: list[tuple[OutputChunk, int, str] | None] = []
        while not self.outputs.empty():
            item = self.outputs.get_nowait()
            if item is None:
                kept.append(None)
            elif self.is_presentation_output(item[2], item[0], turn):
                if retain:
                    retained.append(item)
                else:
                    self.output_bytes -= item[1]
                    self.resolve_terminal_handoff(item[2], turn, False)
            else:
                kept.append(item)
        for item in kept:
            self.outputs.put_nowait(item)
        self.retained_outputs = retained

    def fence_presentation(self, turn: int) -> None:
        snapshot = {
            name: pacer.delivered_ms(turn) for name, pacer in self.pacers.items()
        }
        # Delayed feedback must use this turn's count after the pacer advances.
        self.interrupted_output[turn] = snapshot
        for pacer in self.pacers.values():
            self.output_bytes -= pacer.purge(turn, presentation_only=True)
        self.filter_presentation_outputs(turn, retain=False)
        self.release_hold(turn)
        if self.active_reply_turn == turn:
            self.active_reply_turn = None
            self.active_reply_origin_group_id = None
        else:
            pass

    def resolve_terminal_handoff(
        self,
        name: str,
        turn: int | None,
        delivered: bool,
    ) -> bool:
        pending = self.pending_terminals.get(name)
        if pending is not None and pending[0] == turn:
            self.pending_terminals.pop(name)
            future = pending[1]
            if not future.done():
                future.set_result(delivered)
            else:
                pass
            return True
        else:
            return False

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
        self.filter_presentation_outputs(turn, retain=True)
        self.output_wake.set()

    def send_output_control(self, event: TimedChunk) -> None:
        if self.output_control_sink is not None:
            self.output_control_sink(event)
        else:
            pass

    def clear_turn(self, target: str, event: TimedChunk) -> None:
        self.output_bytes -= self.pacers[target].purge(event.turn)
        if event.turn is not None:
            # Note (ruoyu): Reply data in the client's queue is not delivered until the connection takes it, so the interrupt drops it there too, while a queued control stays because the graph acted on it when publishing it.
            unread_outputs = [
                self.outputs.get_nowait() for _ in range(self.outputs.qsize())
            ]
            for unread_output in unread_outputs:
                if unread_output is None:
                    self.outputs.put_nowait(unread_output)
                else:
                    output, size, name = unread_output
                    if (
                        name == target
                        and output.turn == event.turn
                        and control_type(output) is None
                    ):
                        self.output_bytes -= size
                    else:
                        self.outputs.put_nowait(unread_output)
        else:
            pass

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

    def clear_output(self, name: str, output: OutputChunk, size: int) -> None:
        self.output_bytes -= size
        self.resolve_terminal_handoff(name, output.turn, False)

    async def put_output(self, published: OutputChunk, size: int, name: str) -> None:
        await self.outputs.put((published, size, name))
        self.output_wake.set()

    def sent(self, name: str, output: OutputChunk, size: int) -> None:
        self.output_bytes -= size
        if name in self.pacers:
            self.pacers[name].sent(output)
        else:
            pass

    async def take_output(self) -> tuple[OutputChunk, int, str] | None:
        while True:
            if self.retained_outputs:
                output, _, name = self.retained_outputs[0]
                if self.held_turn is None or not self.is_presentation_output(
                    name, output, self.held_turn
                ):
                    return self.retained_outputs.popleft()
                else:
                    pass
            else:
                pass
            try:
                item = self.outputs.get_nowait()
            except asyncio.QueueEmpty:
                self.output_wake.clear()
                if not self.outputs.empty() or (
                    self.retained_outputs and self.held_turn is None
                ):
                    continue
                else:
                    await self.output_wake.wait()
                continue
            if item is None:
                return None
            elif self.held_turn is not None and self.is_presentation_output(
                item[2], item[0], self.held_turn
            ):
                self.retained_outputs.append(item)
            else:
                return item

    def clear_terminal_handoffs(self) -> None:
        for name, (turn, _) in tuple(self.pending_terminals.items()):
            self.resolve_terminal_handoff(name, turn, False)

    def close(self) -> None:
        # Note (Junnan Li): Close fences output like a route close; queued data is dropped.
        while not self.outputs.empty():
            self.outputs.get_nowait()
        self.retained_outputs.clear()
        self.held_turn = None
        self.output_control_sink = None
        self.output_bytes = 0
        self.outputs.put_nowait(None)
        self.output_wake.set()

    def offer(
        self,
        name: str,
        output: OutputChunk,
        pacer: DeliveryPacer,
    ) -> None:
        size = self.reserve_graph_output(name, output)
        self.output_bytes -= pacer.offer(output, size)

    def put_input_done(
        self,
        name: str,
        chunk: TimedChunk,
        output: OutputChunk,
    ) -> None:
        if self.outputs.full():
            raise SessionOutputBudgetError(
                f"graph node {name!r} confirmed input seq {chunk.seq} while "
                "max_output_chunks outputs wait for the client"
            )
        else:
            self.outputs.put_nowait(
                (output, self.reserve_graph_output(name, output), name)
            )
            self.output_wake.set()

    def reserve_graph_output(self, name: str, output: OutputChunk) -> int:
        """Count an output against max_output_bytes until the client takes it; over the budget fails the graph."""
        size = wire_size(output.to_dict())
        if self.output_bytes + size > self.limits.max_output_bytes:
            raise SessionOutputBudgetError(
                f"output of graph node {name!r} exceeds max_output_bytes "
                f"{self.limits.max_output_bytes}; the client is not reading"
            )
        else:
            self.output_bytes += size
        return size
