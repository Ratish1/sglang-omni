"""Where a streamed speech cell's long chunk gaps go, from hop probe records: each talker step the stream sat out, why.

usage: python3 long_gaps.py --cell c16_events --min-ms 600 <boot> [<boot> ...]

Boots run with baseline.py --probe, OMNI_HOP_PROBE_TALKER_BATCHES=1 and OMNI_HOP_PROBE_THINKER_STEPS=1. A gap is the
time between two code2wav outputs of one stream. Gaps at or over --min-ms are read against gaps under 300 ms:

  talker    decode steps inside the gap and those carrying the stream, the longest decode period, the talker's
            prefill steps and their time
  sat out   decode steps the stream was not in, and the talker batch updates that excluded it waiting for its
            feedback row, its next text or the pad after the thinker's last text ("te"), with its retractions ("aq")
  text      whether the thinker was still sending text, and where the stream's last text chunk ("stream_chunk") and its
            end of text ("stream_done") were: in the talker inbox before the gap, reaching it inside the gap, after the
            gap, or never inside the window
  thinker   busy share, longest step and prefill tokens inside the gap
  loops     the thinker and talker stage loops' longest wake-up delay inside the gap

Per boot it also prints the end of text's path for every stream in the window: the thinker's last text put to the
talker inbox put of its stream_done, and that put to the talker scheduler's read.
"""

import argparse
import bisect
import collections
import statistics

from chunk_gap_parts import load_records

WAITS = ("feedback", "text", "pad", "data")
DONE_PLACES = ("before", "inside", "after", "missing")
LOOPS = ("stage:thinker", "stage:talker_ar")
KINDS = ("tb", "tr", "ts", "tz", "te", "aq", "lag1")


def in_window(times: list[int], start_ns: float, end_ns: float) -> slice:
    """Indices of the sorted times in (start_ns, end_ns]."""
    return slice(
        bisect.bisect_right(times, start_ns), bisect.bisect_right(times, end_ns)
    )


def place(ns: int | None, start_ns: int, end_ns: int) -> str:
    """Where an arrival falls against a gap: before it, inside it, after it, or not inside the window."""
    if ns is None:
        return "missing"
    elif ns <= start_ns:
        return "before"
    elif ns <= end_ns:
        return "inside"
    else:
        return "after"


class BootRecords:
    """One boot's probe records inside a cell's window, sorted for interval reads."""

    def __init__(self, boot: str, cell: str) -> None:
        events, queue, _, _ = load_records(boot, cell, kinds=KINDS)
        by_kind = collections.defaultdict(list)
        for event in events:
            by_kind[event["k"]].append(event)
        self.decode_steps = by_kind["tb"]
        self.decode_ns = [step["ns"] for step in self.decode_steps]
        self.prefill_results = [
            result for result in by_kind["tr"] if result["mode"] != "DECODE"
        ]
        self.prefill_ns = [result["ns"] for result in self.prefill_results]
        self.row_waits = by_kind["te"]
        self.row_wait_ns = [record["ns"] for record in self.row_waits]
        self.queued = by_kind["aq"]
        self.queued_ns = [record["ns"] for record in self.queued]
        self.thinker_steps = sorted(
            by_kind["ts"] + by_kind["tz"], key=lambda step: step["ns0"]
        )
        self.thinker_starts = [step["ns0"] for step in self.thinker_steps]
        self.loop_lags = {
            loop: [lag for lag in by_kind["lag1"] if lag["loop"] == loop]
            for loop in LOOPS
        }
        self.loop_lag_ns = {
            loop: [lag["ns"] for lag in lags] for loop, lags in self.loop_lags.items()
        }
        self.outputs = collections.defaultdict(list)
        self.last_text_put = {}
        self.last_text_arrival = {}
        self.done_put = {}
        self.done_read = {}
        for item in queue:
            label, op, rid, kind, target = item[1], item[2], item[4], item[5], item[6]
            if label == "code2wav.out" and op == "put" and kind == "stream":
                self.outputs[rid].append(item[0])
            elif label == "thinker.out" and op == "put" and target == "talker_ar":
                self.last_text_put[rid] = item[0]
            elif label == "talker_ar.in" and kind == "stream_chunk" and op == "put":
                self.last_text_arrival[rid] = item[0]
            elif label == "talker_ar.in" and kind == "stream_done" and op == "put":
                self.done_put.setdefault(rid, item[0])
            elif label == "talker_ar.in" and kind == "stream_done" and op == "get":
                self.done_read.setdefault(rid, item[0])
            else:
                pass

    def gap(self, rid: str, start_ns: int, end_ns: int) -> dict:
        steps = self.decode_steps[in_window(self.decode_ns, start_ns, end_ns)]
        step_ns = [step["ns"] for step in steps]
        prefills = self.prefill_results[in_window(self.prefill_ns, start_ns, end_ns)]
        waits = collections.Counter(
            wait
            for record in self.row_waits[in_window(self.row_wait_ns, start_ns, end_ns)]
            for wait_rid, wait in record["waits"]
            if wait_rid == rid
        )
        retracted = sum(
            1
            for record in self.queued[in_window(self.queued_ns, start_ns, end_ns)]
            if record["rid"] == rid and record["retracted"]
        )
        reach = bisect.bisect_right(self.thinker_starts, end_ns)
        inside = [
            step
            for step in self.thinker_steps[max(0, reach - 400) : reach]
            if step["ns"] > start_ns
        ]
        done_ns = self.done_put.get(rid)
        done_place = place(done_ns, start_ns, end_ns)
        with_stream = sum(rid in step["rids"] for step in steps)
        return {
            "gap_ms": (end_ns - start_ns) / 1e6,
            "decode_steps": len(steps),
            "with_stream": with_stream,
            "sat_out": len(steps) - with_stream,
            **{f"wait_{wait}": waits[wait] for wait in WAITS},
            "retracted": retracted,
            "longest_decode_period_ms": max(
                (later - earlier for earlier, later in zip(step_ns, step_ns[1:])),
                default=end_ns - start_ns,
            )
            / 1e6,
            "talker_prefills": len(prefills),
            "talker_prefill_ms": sum(
                min(result["ns"], end_ns) - max(result["ns0"], start_ns)
                for result in prefills
            )
            / 1e6,
            "thinker_sending": self.last_text_put.get(rid, 0) >= end_ns,
            "text_place": place(self.last_text_arrival.get(rid), start_ns, end_ns),
            "done_place": done_place,
            "done_after_gap_start_ms": (
                (done_ns - start_ns) / 1e6 if done_place == "inside" else None
            ),
            "thinker_busy": sum(
                min(step["ns"], end_ns) - max(step["ns0"], start_ns) for step in inside
            )
            / (end_ns - start_ns),
            "thinker_longest_ms": max(
                ((step["ns"] - step["ns0"]) / 1e6 for step in inside), default=0.0
            ),
            "thinker_prefill_tokens": sum(
                step.get("ext", 0)
                for step in inside
                if step.get("mode", "DECODE") != "DECODE"
            ),
            **{
                f"lag_{loop.split(':')[1]}_ms": max(
                    (
                        lag["late_ms"]
                        for lag in self.loop_lags[loop][
                            in_window(self.loop_lag_ns[loop], start_ns, end_ns)
                        ]
                    ),
                    default=0.0,
                )
                for loop in LOOPS
            },
        }

    def gaps(self, low_ms: float, high_ms: float) -> list[dict]:
        reads = []
        for rid, times in self.outputs.items():
            for start_ns, end_ns in zip(times, times[1:]):
                if low_ms <= (end_ns - start_ns) / 1e6 < high_ms:
                    reads.append(self.gap(rid, start_ns, end_ns))
                else:
                    pass
        return reads


def quantiles(values: list[float]) -> str:
    if not values:
        return "none"
    else:
        pass
    ordered = sorted(values)
    return (
        f"median {statistics.median(ordered):.1f}, p90 {ordered[int(0.9 * (len(ordered) - 1))]:.1f}, "
        f"max {ordered[-1]:.1f} ms ({len(ordered)})"
    )


def summary(label: str, reads: list[dict]) -> None:
    if not reads:
        print(f"  {label}: none")
        return
    else:
        pass

    def mean(key: str) -> float:
        return statistics.fmean(float(read[key]) for read in reads)

    places = collections.Counter(read["done_place"] for read in reads)
    text_places = collections.Counter(read["text_place"] for read in reads)
    done_inside = [
        read["done_after_gap_start_ms"]
        for read in reads
        if read["done_after_gap_start_ms"] is not None
    ]
    print(
        f"  {label}: {len(reads)} gaps, mean {mean('gap_ms'):.0f} ms\n"
        f"    talker: decode steps {mean('decode_steps'):.1f}, with the stream {mean('with_stream'):.1f}, longest "
        f"decode period {mean('longest_decode_period_ms'):.0f} ms, prefill steps {mean('talker_prefills'):.1f} "
        f"taking {mean('talker_prefill_ms'):.0f} ms\n"
        f"    sat out {mean('sat_out'):.1f} steps; updates excluding it waiting for "
        + ", ".join(f"{wait} {mean('wait_' + wait):.1f}" for wait in WAITS)
        + f"; retractions {mean('retracted'):.2f}\n"
        f"    text: thinker still sending {100 * mean('thinker_sending'):.0f} %; last text chunk in the talker inbox "
        + ", ".join(f"{where} {text_places[where]}" for where in DONE_PLACES)
        + "; end of text "
        + ", ".join(f"{where} {places[where]}" for where in DONE_PLACES)
        + (
            f", reaching it {statistics.fmean(done_inside):.0f} ms into the gap"
            if done_inside
            else ""
        )
        + "\n"
        f"    thinker: busy {100 * mean('thinker_busy'):.0f} %, longest step {mean('thinker_longest_ms'):.0f} ms, "
        f"prefill tokens {mean('thinker_prefill_tokens'):.0f}\n"
        f"    loops: longest wake-up delay thinker {mean('lag_thinker_ms'):.0f} ms, talker "
        f"{mean('lag_talker_ar_ms'):.0f} ms"
    )


def end_of_text_paths(records: BootRecords) -> None:
    text_to_inbox = [
        (records.last_text_arrival[rid] - records.last_text_put[rid]) / 1e6
        for rid in records.last_text_arrival
        if rid in records.last_text_put
    ]
    to_inbox = [
        (records.done_put[rid] - records.last_text_put[rid]) / 1e6
        for rid in records.done_put
        if rid in records.last_text_put
    ]
    to_read = [
        (records.done_read[rid] - records.done_put[rid]) / 1e6
        for rid in records.done_read
        if rid in records.done_put
    ]
    print(
        f"  last text: thinker put to talker inbox put {quantiles(text_to_inbox)}\n"
        f"  end of text: last thinker text put to talker inbox put {quantiles(to_inbox)}; inbox put to talker read "
        f"{quantiles(to_read)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True)
    parser.add_argument("--min-ms", type=float, default=600.0)
    parser.add_argument("boots", nargs="+")
    args = parser.parse_args()
    for boot in args.boots:
        records = BootRecords(boot, args.cell)
        print(f"== {boot} ({args.cell})")
        summary(f"gaps >= {args.min_ms:.0f} ms", records.gaps(args.min_ms, 1e9))
        summary("gaps < 300 ms", records.gaps(0.0, 300.0))
        end_of_text_paths(records)


if __name__ == "__main__":
    main()
