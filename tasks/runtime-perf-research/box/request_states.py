"""Where each modality's request time goes in a cell: per stage durations of every request, by its media, per arm.

usage: python3 request_states.py --cell image_beside_videos <run dir> main=b1_main,b2_main dev=b2_dev,b1_dev

Boots ran with verify_loop.py --events and --probe under OMNI_HOP_PROBE_TALKER_BATCHES=1, so each request has its event
files (<boot>/<cell>/events) and the probe's preprocessing record of its media (<boot>/probe, kind "req"). A request is
classed video, image, audio or text by that media. From the first time of each (stage, event), per request:
  preprocessing wait   preprocessing stage_input_received to preprocess_start
  preprocessing        preprocess_start to preprocess_end
  encoders             preprocess_end to the last encoder_end of the encoders it ran (0 without one)
  thinker wait         the later of preprocess_end and the encoders' end to thinker scheduler_prefill_start
  thinker prefill      scheduler_prefill_start to scheduler_prefill_end
  decode               scheduler_prefill_end to thinker stage_complete
  end to end           coordinator request_admission to terminal_response
Prints count, mean, p50 and p95 per class, state and arm, then the change of the arm means.
"""

import argparse
import collections
import glob
import json
import statistics
from pathlib import Path

STATES = (
    "preprocessing wait",
    "preprocessing",
    "encoders",
    "thinker wait",
    "thinker prefill",
    "decode",
    "end to end",
)
ENCODERS = ("image_encoder", "audio_encoder")
VIDEO_MEDIA = {"videos", "video", "video_url"}
IMAGE_MEDIA = {"images", "image_url", "image"}
AUDIO_MEDIA = {"audios", "audio", "audio_url", "input_audio", "audio_bytes"}


def media_classes(boot: Path) -> dict[str, str]:
    classes = {}
    for path in glob.glob(str(boot / "probe" / "*.jsonl")):
        with open(path, encoding="utf-8") as source:
            for line in source:
                item = json.loads(line)
                if not isinstance(item, dict) or item.get("k") != "req":
                    continue
                else:
                    pass
                media = set(item.get("media") or [])
                if media & VIDEO_MEDIA:
                    classes[item["rid"]] = "video"
                elif media & IMAGE_MEDIA:
                    classes[item["rid"]] = "image"
                elif media & AUDIO_MEDIA:
                    classes[item["rid"]] = "audio"
                else:
                    classes[item["rid"]] = "text"
    return classes


def first_events(boot: Path, cell: str) -> dict[str, dict[tuple[str, str], int]]:
    seen: dict[str, dict[tuple[str, str], int]] = collections.defaultdict(dict)
    for path in glob.glob(str(boot / cell / "events" / "events_*.jsonl")):
        with open(path, encoding="utf-8") as source:
            for line in source:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (event["stage"], event["event_name"])
                request = seen[event["request_id"]]
                if key not in request:
                    request[key] = event["timestamp_ns"]
                else:
                    pass
    return seen


def durations(request: dict[tuple[str, str], int]) -> dict[str, float] | None:
    get = request.get
    needed = (
        ("coordinator", "request_admission"),
        ("preprocessing", "stage_input_received"),
        ("preprocessing", "preprocess_start"),
        ("preprocessing", "preprocess_end"),
        ("thinker", "scheduler_prefill_start"),
        ("thinker", "scheduler_prefill_end"),
        ("thinker", "stage_complete"),
        ("coordinator", "terminal_response"),
    )
    if any(get(key) is None for key in needed):
        return None
    else:
        pass
    preprocess_end = get(("preprocessing", "preprocess_end"))
    encoder_ends = [
        get((stage, "encoder_end"))
        for stage in ENCODERS
        if get((stage, "encoder_end")) is not None
    ]
    ready = max([preprocess_end, *encoder_ends])

    def ms(start: tuple[str, str], end: tuple[str, str]) -> float:
        return (get(end) - get(start)) / 1e6

    return {
        "preprocessing wait": ms(
            ("preprocessing", "stage_input_received"),
            ("preprocessing", "preprocess_start"),
        ),
        "preprocessing": ms(
            ("preprocessing", "preprocess_start"), ("preprocessing", "preprocess_end")
        ),
        "encoders": (ready - preprocess_end) / 1e6,
        "thinker wait": (get(("thinker", "scheduler_prefill_start")) - ready) / 1e6,
        "thinker prefill": ms(
            ("thinker", "scheduler_prefill_start"), ("thinker", "scheduler_prefill_end")
        ),
        "decode": ms(
            ("thinker", "scheduler_prefill_end"), ("thinker", "stage_complete")
        ),
        "end to end": ms(
            ("coordinator", "request_admission"), ("coordinator", "terminal_response")
        ),
    }


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(q * len(ordered)), len(ordered) - 1)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("arms", nargs="+")
    args = parser.parse_args()
    rows: dict[str, dict[str, list[dict[str, float]]]] = {}
    for spec in args.arms:
        name, boots = spec.split("=")
        rows[name] = collections.defaultdict(list)
        for boot in boots.split(","):
            classes = media_classes(args.run_dir / boot)
            for request_id, request in first_events(
                args.run_dir / boot, args.cell
            ).items():
                row = durations(request)
                if row is not None:
                    rows[name][classes.get(request_id, "unknown")].append(row)
                else:
                    pass
    names = list(rows)
    for request_class in sorted(
        {cls for by_class in rows.values() for cls in by_class}
    ):
        print(f"== {request_class}")
        for name in names:
            class_rows = rows[name].get(request_class, [])
            print(f"  {name}: {len(class_rows)} requests")
            for state in STATES:
                values = [row[state] for row in class_rows]
                if values:
                    print(
                        f"    {state:18s} mean {statistics.fmean(values):9.1f}  p50 {quantile(values, 0.5):9.1f}  "
                        f"p95 {quantile(values, 0.95):9.1f} ms"
                    )
                else:
                    pass
        for other in names[1:]:
            base_rows, other_rows = rows[names[0]].get(request_class), rows[other].get(
                request_class
            )
            if not base_rows or not other_rows:
                continue
            else:
                pass
            print(
                f"  {other} against {names[0]}: "
                + ", ".join(
                    f"{state} {statistics.fmean(r[state] for r in other_rows) - statistics.fmean(r[state] for r in base_rows):+.1f} ms"
                    for state in STATES
                )
            )


if __name__ == "__main__":
    main()
