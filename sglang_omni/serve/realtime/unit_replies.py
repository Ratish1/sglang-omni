# SPDX-License-Identifier: Apache-2.0
"""What a client was given of a native model's reply, unit by unit."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from sglang_omni.proto.session import OutputChunk
from sglang_omni.proto.streams import (
    REPLY_TRUNCATED,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_STARTED,
    control_type,
)
from sglang_omni.serve.realtime.types import PCM16_BYTES_PER_SAMPLE, samples_to_ms


@dataclass(frozen=True, kw_only=True)
class DeliveredUnit:
    """A unit whose output the client received, and where its audio ends in the reply's audio."""

    unit_index: int
    audio_end_ms: float
    is_partial: bool = False


@dataclass(kw_only=True)
class Reply:
    """What the pipeline gave the client of the latest reply, read or not, and the unit a stop or a truncate keeps it through."""

    turn: int | None
    start_unit_index: int
    audio_samples: int = 0
    is_cancelled: bool = False
    delivered_units: list[DeliveredUnit] = field(default_factory=list)
    keep_through_unit: int | None = None
    completed_input_unit_index: int | None = None

    @property
    def is_open(self) -> bool:
        return self.completed_input_unit_index is None

    @property
    def last_delivered_unit(self) -> int:
        if not self.delivered_units:
            return self.start_unit_index - 1
        elif self.delivered_units[-1].is_partial:
            return self.played_through_unit(self.delivered_units[-1].audio_end_ms)
        else:
            return self.delivered_units[-1].unit_index

    def played_through_unit(self, audio_end_ms: float) -> int:
        """The last delivered unit whose audio had fully ended at audio_end_ms, so a position inside a unit rounds down; the unit before the first one when none had."""
        played_unit_indices = [
            unit.unit_index
            for unit in self.delivered_units
            if not unit.is_partial and unit.audio_end_ms <= audio_end_ms
        ]
        if played_unit_indices:
            return played_unit_indices[-1]
        else:
            return self.start_unit_index - 1


class UnitReplies:
    """The latest reply of a model whose history is cut by whole units: the units the client was given, which a stop and a truncate cut by, and when the tail after the input's end is over."""

    def __init__(self, output_sample_rate_hz: int) -> None:
        self.output_sample_rate_hz = output_sample_rate_hz
        self.reply: Reply | None = None
        self.tail_cap_reached = False

    def record(self, output: OutputChunk) -> OutputChunk | None:
        """Note what an output adds to the latest reply, or that it ends it, and return it as the client is to have it: a reply the client had stopped ends interrupted, and one the tail's cap ended is truncated."""
        reply = self.reply
        if output.kind == "input_done":
            return output
        elif control_type(output) == TURN_STARTED:
            self.reply = Reply(turn=output.turn, start_unit_index=output.input_seq)
            return output
        elif reply is None or not reply.is_open or output.turn != reply.turn:
            return output
        elif control_type(output) == TURN_DONE:
            reply.completed_input_unit_index = output.input_seq
            if reply.is_cancelled:
                return replace(output, payload={"type": TURN_INTERRUPTED})
            elif self.tail_cap_reached:
                payload = {"type": TURN_DONE, REPLY_TRUNCATED: True}
                return replace(output, payload=payload)
            else:
                return output
        elif reply.is_cancelled:
            # note (ruoyu): The client stopped this reply, so what the pipeline still produces for its turn is not played.
            return None
        else:
            self.record_unit(reply, output)
            return output

    def record_unit(self, reply: Reply, output: OutputChunk) -> None:
        """Note that the client was given output of the unit; a unit vocoded in several chunks ends where its last chunk ends, so a position between its chunks still rounds down to the unit before it."""
        value = output.payload
        latest = reply.delivered_units[-1] if reply.delivered_units else None
        is_same_unit = latest is not None and latest.unit_index == output.input_seq
        is_partial = value["is_partial"]
        # note (cuzmi): A unit that only hands off a task still reached the client, so a stop keeps it in the history the task's result answers.
        if value["text"] or value["pcm"] or value["calls"]:
            reply.audio_samples += len(value["pcm"]) // PCM16_BYTES_PER_SAMPLE
            delivered_unit = DeliveredUnit(
                unit_index=output.input_seq,
                audio_end_ms=samples_to_ms(
                    reply.audio_samples, self.output_sample_rate_hz
                ),
                is_partial=is_partial,
            )
            if is_same_unit:
                reply.delivered_units[-1] = delivered_unit
            else:
                reply.delivered_units.append(delivered_unit)
        elif is_same_unit and latest.is_partial and not is_partial:
            reply.delivered_units[-1] = replace(latest, is_partial=False)
        else:
            pass

    def stop(self) -> Reply | None:
        """Stop the open reply after the units the client was given; None when no reply is left to stop."""
        reply = self.reply
        if reply is None or not reply.is_open or reply.is_cancelled:
            return None
        else:
            reply.is_cancelled = True
            reply.keep_through_unit = reply.last_delivered_unit
            return reply

    def cut(self, turn: int | None, audio_end_ms: float) -> Reply | None:
        """Cut the reply of turn after the last unit whose audio had ended at audio_end_ms, never past the units a stop or an earlier cut kept; None when nothing more goes."""
        reply = self.reply
        if (
            reply is None
            or reply.turn != turn
            or (reply.is_open and not reply.is_cancelled)
        ):
            # note (luojiaxuan): Only the latest reply's units are still in reach of a cut, and an open reply the client has not stopped goes on past any cut.
            return None
        else:
            keep_through_unit = reply.played_through_unit(audio_end_ms)
        if (
            reply.keep_through_unit is not None
            and keep_through_unit >= reply.keep_through_unit
        ):
            return None
        else:
            reply.keep_through_unit = keep_through_unit
            return reply

    def has_ended_after(self, input_unit_index: int) -> bool:
        """Whether the latest reply ended at input_unit_index or later."""
        return (
            self.reply is not None
            and not self.reply.is_open
            and self.reply.completed_input_unit_index >= input_unit_index
        )

    def is_tail_over(self, input_unit_index: int) -> bool:
        """Whether nothing more is to be heard after input_unit_index: the reply ended, or the client stopped it with that unit already given."""
        return self.has_ended_after(input_unit_index) or (
            self.reply is not None
            and self.reply.is_open
            and self.reply.is_cancelled
            and self.reply.last_delivered_unit >= input_unit_index
        )
