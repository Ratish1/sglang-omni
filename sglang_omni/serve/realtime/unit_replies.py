# SPDX-License-Identifier: Apache-2.0
"""What a client was given of a native model's reply, unit by unit."""

from __future__ import annotations

from dataclasses import dataclass, field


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
    is_open: bool = True
    is_cancelled: bool = False
    delivered_units: list[DeliveredUnit] = field(default_factory=list)
    keep_through_unit: int | None = None
    completed_input_unit_index: int | None = None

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
