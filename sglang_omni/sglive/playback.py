# SPDX-License-Identifier: Apache-2.0
"""What the client of a Session hears: its output queue, the pacers and the reply it plays."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field

from sglang_omni.pipeline.session_delivery import DeliveryPacer
from sglang_omni.pipeline.sessions import OutputControlSink
from sglang_omni.proto.session import OutputChunk
from sglang_omni.proto.streams import is_presentation_chunk


@dataclass(kw_only=True)
class Playback:
    """The client queue of one Session, one pacer per node publishing audio, and the active, held and interrupted replies."""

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
    output_end_ms: float = 0.0
    reply_start_ms: float = 0.0
    next_output: int = 0
    has_output_consumer: bool = False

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
