# SPDX-License-Identifier: Apache-2.0
"""Real-time delivery of reply audio from a Session to its client."""

from __future__ import annotations

import asyncio
import math
from collections import deque
from dataclasses import replace

from sglang_omni.proto.session import OutputChunk, wire_size
from sglang_omni.proto.streams import (
    AUDIO_FORMATS,
    PCM16_STEREO,
    PCM_F32,
    TURN_DONE,
    TURN_INTERRUPTED,
    control_type,
    is_interrupted_reply,
    is_presentation_chunk,
    is_reply_report,
)

# Note (Junnan Li): Once a held chunk is cut at the horizon, the next cut waits until at least this much more may leave.
MIN_SLICE_MS = 40

Budgeted = tuple[OutputChunk, int]


def split_audio(
    output: OutputChunk, size: int, head_ms: float
) -> tuple[Budgeted, Budgeted] | None:
    """The first head_ms of an audio chunk and the rest, cut on a sample boundary, or None when head_ms holds no whole sample; the two sizes add up to size."""
    payload = output.payload
    assert isinstance(payload, bytes)
    sample_bytes = 4 if output.format in (PCM_F32, PCM16_STEREO) else 2
    cut = (
        int(len(payload) * head_ms / output.duration_ms) // sample_bytes * sample_bytes
    )
    if cut == 0:
        return None
    else:
        pass
    head_duration_ms = output.duration_ms * cut / len(payload)
    head = replace(
        output, duration_ms=head_duration_ms, payload=payload[:cut], eos=False
    )
    tail = replace(
        output,
        t_start_ms=output.t_start_ms + head_duration_ms,
        duration_ms=output.duration_ms - head_duration_ms,
        payload=payload[cut:],
    )
    head_size = min(wire_size(head.to_dict()), size)
    return (head, head_size), (tail, size - head_size)


class DeliveryPacer:
    """The outputs of one node on their way to the client, with the bytes each holds of the output budget.

    offer queues an output and release returns what may leave now, in
    order, contiguous audio of one turn joined into chunks of at most the
    lead; the deliverer keeps what it has not yet handed on in unsent.
    wake is set whenever the queue changes.
    """

    def __init__(self, lead_ms: float, wake: asyncio.Event) -> None:
        self.lead_ms = lead_ms
        self.wake = wake
        self.items: deque[Budgeted] = deque()
        self.unsent: deque[Budgeted] = deque()
        # note (luojiaxuan): The client plays a reply from its first audio, so the release of a turn's first audio starts the reply's real time; audio before any turn's is not paced.
        self.reply_start_ms = 0.0
        self.reply_started_at = -math.inf
        self.clock_turn: int | None = None
        self.is_input_ended = False
        # Note (Junnan Li): The audio of the latest turn handed to the client, so an interrupt can say how much of its reply left the server.
        self.sent_turn: int | None = None
        self.sent_ms = 0.0
        # note (luojiaxuan): Where the released audio of released_turn ends on its reply's timeline; its turn.done leaves once the client has played that far.
        self.released_turn: int | None = None
        self.released_end_ms = 0.0
        self.paused_turn: int | None = None
        self.paused_at: float | None = None
        # note (ratish): The outputs the last release held, at the front of items: presentation, or a paused turn's reports, so they stay held from the first one still held until a pause or resume changes the rule, and a release reads only those up to it and what arrived since.
        self.held_count = 0

    def offer(self, output: OutputChunk, size: int) -> int:
        """Queue an output; returns the budgeted bytes a turn.interrupted dropped from its turn."""
        if control_type(output) == TURN_INTERRUPTED:
            dropped = self.purge(output.turn)
        else:
            dropped = 0
        self.items.append((output, size))
        self.wake.set()
        return dropped

    def purge(self, turn: int | None, *, presentation_only: bool = False) -> int:
        """Drop the held and the unsent chunks of the turn; returns their budgeted bytes."""
        if turn is None:
            return 0
        else:
            dropped = 0
            for queue in (self.items, self.unsent):
                kept = [
                    (output, size)
                    for output, size in queue
                    if not self.is_purgeable(output, turn, presentation_only)
                ]
                dropped += sum(size for _, size in queue) - sum(
                    size for _, size in kept
                )
                queue.clear()
                queue.extend(kept)
            self.held_count = 0
            if self.paused_turn == turn:
                self.paused_turn = None
                self.paused_at = None
            else:
                pass
            self.wake.set()
            return dropped

    def is_purgeable(
        self, output: OutputChunk, turn: int, presentation_only: bool
    ) -> bool:
        if not presentation_only:
            return is_interrupted_reply(output, turn)
        elif output.turn == turn and is_presentation_chunk(output):
            return True
        else:
            return False

    def is_held(self, output: OutputChunk) -> bool:
        return (
            self.paused_turn is not None
            and output.turn == self.paused_turn
            and (is_presentation_chunk(output) or is_reply_report(output))
        )

    def pause(self, turn: int, now: float) -> None:
        if self.paused_turn == turn:
            return
        else:
            self.paused_turn = turn
            self.paused_at = now
            self.items.extendleft(reversed(self.unsent))
            self.unsent.clear()
            self.held_count = 0
            self.wake.set()

    def resume(self, turn: int, now: float) -> None:
        if self.paused_turn != turn:
            return
        else:
            pass
        if self.clock_turn == turn and self.paused_at is not None:
            self.reply_started_at += now - self.paused_at
        else:
            pass
        self.paused_turn = None
        self.paused_at = None
        self.held_count = 0
        self.wake.set()

    def sent(self, output: OutputChunk) -> None:
        """Count an output handed to the client toward its turn's delivered audio."""
        if output.kind == "data" and output.format in AUDIO_FORMATS:
            if output.turn != self.sent_turn:
                self.sent_turn, self.sent_ms = output.turn, 0.0
            else:
                pass
            self.sent_ms += output.duration_ms
        else:
            pass

    def delivered_ms(self, turn: int) -> float:
        """The audio of the turn handed to the client, from the reply's first sample."""
        if turn == self.sent_turn:
            return self.sent_ms
        else:
            return 0.0

    def clear(self) -> None:
        """Drop every output, held and unsent."""
        self.items.clear()
        self.unsent.clear()
        self.held_count = 0

    def end_input(self) -> None:
        self.is_input_ended = True
        self.wake.set()

    def horizon_ms(self, now: float) -> float:
        return self.reply_start_ms + (now - self.reply_started_at) * 1000 + self.lead_ms

    def take_audio(self, released: list[Budgeted], audio: Budgeted) -> None:
        output, _ = audio
        self.released_turn = output.turn
        self.released_end_ms = output.t_start_ms + output.duration_ms
        released.append(audio)

    def admit(
        self, output: OutputChunk, size: int, now: float, released: list[Budgeted]
    ) -> Budgeted | None:
        """Release an output no held output precedes, whole or its audio before the horizon; returns what stays held."""
        if self.is_held(output):
            return output, size
        elif (
            output.kind == "data"
            and output.format in AUDIO_FORMATS
            and not self.is_input_ended
        ):
            if output.turn != self.clock_turn:
                self.clock_turn = output.turn
                self.reply_start_ms = output.t_start_ms
                self.reply_started_at = now
            else:
                pass
            horizon_ms = self.horizon_ms(now)
            if output.t_start_ms >= horizon_ms:
                return output, size
            elif output.t_start_ms + output.duration_ms > horizon_ms and output.payload:
                split = split_audio(output, size, horizon_ms - output.t_start_ms)
                if split is None:
                    return output, size
                else:
                    head, tail = split
                    self.take_audio(released, head)
                    return tail
            else:
                self.take_audio(released, (output, size))
                return None
        elif (
            control_type(output) == TURN_DONE
            and not self.is_input_ended
            and output.turn == self.released_turn
            and self.horizon_ms(now) - self.lead_ms < self.released_end_ms
        ):
            return output, size
        else:
            released.append((output, size))
            return None

    def release(self, now: float) -> list[Budgeted]:
        self.wake.clear()
        released: list[Budgeted] = []
        arrived: deque[Budgeted] = deque()
        for _ in range(len(self.items) - self.held_count):
            arrived.appendleft(self.items.pop())
        while self.items:
            output, size = self.items.popleft()
            kept = self.admit(output, size, now, released)
            if kept is not None:
                self.items.appendleft(kept)
                break
            else:
                pass
        for output, size in arrived:
            if not self.items:
                kept = self.admit(output, size, now, released)
                if kept is not None:
                    self.items.append(kept)
                else:
                    pass
            elif is_presentation_chunk(output) or self.is_held(output):
                self.items.append((output, size))
            else:
                released.append((output, size))
        self.held_count = len(self.items)
        # Note (Junnan Li): The input's end or a late release lets many held chunks out at once; contiguous audio of one turn leaves as one chunk per lead, the most pacing ever lets the client hold.
        coalesced: list[Budgeted] = []
        for output, size in released:
            previous, previous_size = coalesced[-1] if coalesced else (None, 0)
            if (
                previous is not None
                and output.kind == "data"
                and output.format in AUDIO_FORMATS
                and previous.kind == "data"
                and previous.format == output.format
                and previous.turn == output.turn
                and not previous.eos
                and math.isclose(
                    previous.t_start_ms + previous.duration_ms, output.t_start_ms
                )
                and previous.duration_ms + output.duration_ms <= self.lead_ms
            ):
                coalesced[-1] = (
                    replace(
                        previous,
                        duration_ms=previous.duration_ms + output.duration_ms,
                        payload=previous.payload + output.payload,
                        eos=output.eos,
                    ),
                    previous_size + size,
                )
            else:
                coalesced.append((output, size))
        return coalesced

    def delay_s(self, now: float) -> float | None:
        """Seconds from now until the first held item may leave; None when none is held or the first waits for a resume."""
        if not self.items:
            return None
        else:
            output, _ = self.items[0]
        if self.is_held(output):
            return None
        elif control_type(output) == TURN_DONE:
            due_ms = self.released_end_ms + self.lead_ms
        else:
            due_ms = output.t_start_ms + min(output.duration_ms, MIN_SLICE_MS)
        return max(
            self.reply_started_at
            + (due_ms - self.reply_start_ms - self.lead_ms) / 1000
            - now,
            0,
        )
