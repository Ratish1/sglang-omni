# SPDX-License-Identifier: Apache-2.0
"""Prefill deferral sized from the step a streaming row sat through, against a stub scheduler on a fake clock."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("sglang")

import torch  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402

from sglang_omni.scheduling import omni_scheduler  # noqa: E402
from sglang_omni.scheduling.omni_scheduler import OmniScheduler  # noqa: E402

FRAME_S = 0.08


def make_row(*, streams: bool, decoding: bool = True, finished: bool = False):
    return SimpleNamespace(
        streams=streams,
        output_ids=[1] if decoding else [],
        finished=lambda: finished,
    )


class StubScheduler:
    """The attribute surface defer_prefill_for_streaming_rows touches."""

    defer_prefill_for_streaming_rows = OmniScheduler.defer_prefill_for_streaming_rows

    def __init__(self, *, tp_size: int = 1, armed_rounds: int = 0) -> None:
        self.streaming_frame_s = FRAME_S
        self.feeds_streaming_consumer = lambda request: request.streams
        self.last_step_result_s = None
        self.decode_seconds_since_prefill = 0.0
        self.decode_rounds_since_prefill = 0
        self.decode_period_s = None
        self._prefill_decode_interval_remaining = armed_rounds  # noqa: leading-underscore  # upstream's prefill decode interval counter
        self.running_batch = SimpleNamespace(reqs=[])
        self.tp_size = tp_size
        self.tp_cpu_group = object()

    @property
    def deferred_rounds(self) -> int:
        rounds = (
            self._prefill_decode_interval_remaining
        )  # noqa: leading-underscore  # upstream's prefill decode interval counter
        return rounds


class Clock:
    def __init__(self) -> None:
        self.now_s = 100.0

    def __call__(self) -> float:
        return self.now_s


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(omni_scheduler.time, "monotonic", fake)
    return fake


def run_step(
    scheduler: StubScheduler,
    clock: Clock,
    mode: ForwardMode,
    seconds: float,
    rows: list[SimpleNamespace],
    *,
    after_idle_gap: bool = False,
) -> None:
    batch = SimpleNamespace(
        forward_mode=mode,
        reqs=rows,
        launch_ts=clock.now_s,
        after_idle_gap=after_idle_gap,
    )
    clock.now_s += seconds
    scheduler.defer_prefill_for_streaming_rows(batch)


def test_prefill_step_defers_prefill_for_the_rounds_a_streaming_row_needs(
    clock: Clock,
) -> None:
    """A 300 ms video prefill step gave a streaming row one token, one 80 ms frame of audio, and prefill ran again on the next round, so the row fell behind playback."""
    scheduler = StubScheduler()
    run_step(scheduler, clock, ForwardMode.DECODE, 0.02, [make_row(streams=True)])
    run_step(scheduler, clock, ForwardMode.MIXED, 0.3, [make_row(streams=True)])

    assert scheduler.deferred_rounds == 4


def test_cadence_is_the_mean_of_the_decode_rounds_since_the_last_prefill(
    clock: Clock,
) -> None:
    """The last decode round alone set the cadence, so one round stalled behind another process's kernels on a shared card deferred prefill for rounds the streaming rows did not need."""
    scheduler = StubScheduler()
    run_step(scheduler, clock, ForwardMode.MIXED, 0.05, [make_row(streams=True)])
    run_step(scheduler, clock, ForwardMode.DECODE, 0.005, [make_row(streams=True)])
    run_step(scheduler, clock, ForwardMode.DECODE, 0.035, [make_row(streams=True)])
    run_step(scheduler, clock, ForwardMode.MIXED, 0.3, [make_row(streams=True)])

    assert scheduler.deferred_rounds == 4


@pytest.mark.parametrize(
    ("rows", "decode_s", "prefill_s"),
    [
        ([make_row(streams=False)], 0.02, 0.3),
        ([make_row(streams=True, decoding=False)], 0.02, 0.3),
        ([make_row(streams=True, finished=True)], 0.02, 0.3),
        ([make_row(streams=True)], 0.02, 0.05),
        ([make_row(streams=True)], 0.09, 0.3),
    ],
    ids=[
        "no streaming row",
        "streaming row still prefilling",
        "streaming row finished",
        "step within a frame",
        "decode round slower than a frame",
    ],
)
def test_prefill_runs_on_when_deferral_cannot_help_a_streaming_row(
    clock: Clock, rows: list[SimpleNamespace], decode_s: float, prefill_s: float
) -> None:
    scheduler = StubScheduler()
    run_step(scheduler, clock, ForwardMode.DECODE, decode_s, rows)
    run_step(scheduler, clock, ForwardMode.MIXED, prefill_s, rows)

    assert scheduler.deferred_rounds == 0


def test_prefill_runs_on_before_any_decode_round_is_timed(clock: Clock) -> None:
    scheduler = StubScheduler()
    run_step(scheduler, clock, ForwardMode.EXTEND, 0.3, [make_row(streams=True)])

    assert scheduler.deferred_rounds == 0


def test_step_after_an_idle_gap_is_timed_from_its_launch(clock: Clock) -> None:
    scheduler = StubScheduler()
    run_step(scheduler, clock, ForwardMode.DECODE, 0.02, [make_row(streams=True)])
    clock.now_s += 5.0
    run_step(
        scheduler,
        clock,
        ForwardMode.MIXED,
        0.13,
        [make_row(streams=True)],
        after_idle_gap=True,
    )

    assert scheduler.deferred_rounds == 1


def test_an_armed_interval_keeps_its_longer_deferral(clock: Clock) -> None:
    scheduler = StubScheduler(armed_rounds=22)
    run_step(scheduler, clock, ForwardMode.DECODE, 0.02, [make_row(streams=True)])
    run_step(scheduler, clock, ForwardMode.MIXED, 0.3, [make_row(streams=True)])

    assert scheduler.deferred_rounds == 22


def test_tensor_parallel_ranks_defer_the_longest_rank_deferral(
    monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    """Each rank timed its own steps, so ranks deferring their own counts would pick different batches and stall each other's collectives."""
    reduced: list[tuple[int, object, object]] = []

    def all_reduce(tensor: torch.Tensor, op: object, group: object) -> None:
        reduced.append((int(tensor.item()), op, group))
        tensor.fill_(7)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    scheduler = StubScheduler(tp_size=2)
    run_step(scheduler, clock, ForwardMode.DECODE, 0.02, [make_row(streams=True)])
    run_step(scheduler, clock, ForwardMode.MIXED, 0.05, [make_row(streams=True)])

    assert reduced == [(0, torch.distributed.ReduceOp.MAX, scheduler.tp_cpu_group)]
    assert scheduler.deferred_rounds == 7
