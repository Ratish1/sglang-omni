"""Requests without video through the Qwen3-Omni preprocessing stage, CPU only: how fast its serial path drains a backlog.

usage: OMP_NUM_THREADS=8 PYTHONPATH=<tree> taskset -c <cpus> python3 serial_stage_rate.py --out x.json [--limit 8]

The served MMSU c64 cell keeps more requests waiting at preprocessing than one thread can run, so the stage's serial
drain rate bounds it. The stage is built by the tree's own factory (--limit is max_running_video_requests on a tree that
has it; without it the factory's defaults) and fed one backlog per modality: MMSU audio, MMMU validation images, SeedTTS
EN speech with its reference voice. Two passes; the second is read: requests a second, CPU ms a request (the whole
process), and each request's output tensor hashes, so two trees' outputs can be compared request by request.
"""

import argparse
import gc
import glob
import inspect
import json
import os
import re
import resource
import statistics
import threading
import time
from pathlib import Path

from preprocess_stage_bench import MODEL, tensor_hashes

import sglang_omni.models.qwen3_omni.components.preprocessor as preprocessor_module
import sglang_omni.models.qwen3_omni.stages as qwen_stages
from benchmarks.dataset.mmmu import load_mmmu_samples
from benchmarks.dataset.mmsu import load_mmsu_samples
from benchmarks.dataset.seedtts import load_seedtts_samples
from benchmarks.dataset.videomme import load_videomme_samples
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage

MMSU = "ddwang2000/MMSU"
SEEDTTS = "zhaochenyang20/seed-tts-eval-arrow"
VIDEOMME_CI = "zhaochenyang20/Video_MME_ci"
BACKLOG = {"audio": 600, "image": 200, "speech": 400}
PASSES = 2


def backlogs() -> dict[str, list[dict[str, object]]]:
    """Each modality's request inputs, in the forms preprocess_threads.py sends."""
    audio = [
        {
            "messages": [{"role": "user", "content": sample.question}],
            "audios": [sample.audio_path],
        }
        for sample in load_mmsu_samples(BACKLOG["audio"], repo_id=MMSU)
    ]
    image = [
        {
            "messages": [{"role": "user", "content": sample.prompt}],
            "images": list(sample.image_data_uris),
        }
        for sample in load_mmmu_samples()[: BACKLOG["image"]]
    ]
    speech = [
        {
            "messages": [{"role": "user", "content": sample.target_text}],
            "audios": [sample.ref_audio],
        }
        for sample in load_seedtts_samples(SEEDTTS, BACKLOG["speech"], split="en")
    ]
    return {"audio": audio, "image": image, "speech": speech}


class GcClock:
    """Garbage collection pauses since restart, per generation: their count and total ms."""

    def __init__(self) -> None:
        self.started_s: dict[int, float] = {}
        self.count = [0, 0, 0]
        self.total_s = [0.0, 0.0, 0.0]
        gc.callbacks.append(self.on_gc)

    def on_gc(self, phase: str, info: dict[str, int]) -> None:
        generation = info["generation"]
        if phase == "start":
            self.started_s[generation] = time.perf_counter()
        else:
            self.count[generation] += 1
            self.total_s[generation] += time.perf_counter() - self.started_s.pop(
                generation, time.perf_counter()
            )

    def restart(self) -> None:
        self.count = [0, 0, 0]
        self.total_s = [0.0, 0.0, 0.0]

    def totals(self) -> dict[str, list[float]]:
        return {
            "gc_count": list(self.count),
            "gc_ms": [round(seconds * 1e3, 1) for seconds in self.total_s],
        }


class CallClock:
    """Wall ms a request spends in the preprocess call, the HF processor call and the audio loads, wrapped on their
    classes and module, so the shared processor and every copy are timed alike."""

    def __init__(self) -> None:
        self.seconds = {"process": 0.0, "processor": 0.0, "audio_load": 0.0}
        preprocessor_class = preprocessor_module.Qwen3OmniPreprocessor
        processor_class = preprocessor_module.Qwen3OmniMoeProcessor
        call_impl = preprocessor_class.call_impl
        processor_call = processor_class.__call__
        load_audio = preprocessor_module.ensure_audio_list_async
        clock = self

        async def timed_call_impl(self, *args, **kwargs):
            started = time.perf_counter()
            try:
                return await call_impl(self, *args, **kwargs)
            finally:
                clock.seconds["process"] += time.perf_counter() - started

        def timed_processor_call(self, *args, **kwargs):
            started = time.perf_counter()
            try:
                return processor_call(self, *args, **kwargs)
            finally:
                clock.seconds["processor"] += time.perf_counter() - started

        async def timed_load_audio(*args, **kwargs):
            started = time.perf_counter()
            try:
                return await load_audio(*args, **kwargs)
            finally:
                clock.seconds["audio_load"] += time.perf_counter() - started

        preprocessor_class.call_impl = timed_call_impl
        processor_class.__call__ = timed_processor_call
        preprocessor_module.ensure_audio_list_async = timed_load_audio

    def restart(self) -> None:
        self.seconds = dict.fromkeys(self.seconds, 0.0)

    def totals(self, requests: int) -> dict[str, float]:
        return {
            f"{name}_ms_per_request": round(seconds / requests * 1e3, 3)
            for name, seconds in self.seconds.items()
        }


SERIAL_THREAD_NAME = "stage-serial"


def align(prefix: str, arms: int, stage: str) -> None:
    """Wait until every arm of a same-time pair reaches stage, so arms sharing a socket measure the same phase over the
    same seconds; a no-op without a prefix."""
    if not prefix:
        return
    else:
        pass
    Path(f"{prefix}.{stage}.{os.getpid()}").touch()
    deadline = time.monotonic() + 1800
    while len(glob.glob(f"{glob.escape(prefix)}.{stage}.*")) < arms:
        if time.monotonic() > deadline:
            raise TimeoutError(f"{arms} arms never all reached {stage}")
        else:
            time.sleep(0.05)


def override_pool_intraop(threads_by_prefix: dict[str, int]) -> None:
    """Build the stage's pools of the named thread prefixes on the given intra-op threads (a tree with thread_pool_with_intraop_threads)."""
    build_pool = qwen_stages.thread_pool_with_intraop_threads

    def build(*, max_workers: int, intraop_threads: int, thread_name_prefix: str):
        return build_pool(
            max_workers=max_workers,
            intraop_threads=threads_by_prefix.get(thread_name_prefix, intraop_threads),
            thread_name_prefix=thread_name_prefix,
        )

    qwen_stages.thread_pool_with_intraop_threads = build


def run_scheduler(scheduler: object) -> None:
    # note (ratish): a native thread starts with its creator's name, so naming this thread before its first torch op names the OpenMP workers it starts.
    Path(f"/proc/self/task/{threading.get_native_id()}/comm").write_text(
        SERIAL_THREAD_NAME
    )
    scheduler.start()


def thread_switches() -> dict[int, tuple[str, int, int]]:
    """Each thread of this process: its group (py: and the Python name for a Python thread, native: and the native name
    for any other, such as an OpenMP worker), its voluntary and its involuntary context switches so far.
    """
    python_names = {thread.native_id: thread.name for thread in threading.enumerate()}
    threads = {}
    for task in Path("/proc/self/task").iterdir():
        tid = int(task.name)
        try:
            comm = (task / "comm").read_text().strip()
            status = dict(
                line.split(":\t", 1)
                for line in (task / "status").read_text().splitlines()
                if ":\t" in line
            )
        except FileNotFoundError:
            continue
        name = f"py:{python_names[tid]}" if tid in python_names else f"native:{comm}"
        threads[tid] = (
            re.sub(r"[_-]?\d+$", "", name),
            int(status["voluntary_ctxt_switches"]),
            int(status["nonvoluntary_ctxt_switches"]),
        )
    return threads


def switch_counts(
    before: dict[int, tuple[str, int, int]], after: dict[int, tuple[str, int, int]]
) -> dict[str, dict[str, int]]:
    """Per thread group: threads alive at the end, and their voluntary and involuntary context switches between."""
    groups: dict[str, dict[str, int]] = {}
    for tid, (group, voluntary, involuntary) in after.items():
        _, voluntary_before, involuntary_before = before.get(tid, (group, 0, 0))
        counts = groups.setdefault(
            group, {"threads": 0, "voluntary": 0, "involuntary": 0}
        )
        counts["threads"] += 1
        counts["voluntary"] += voluntary - voluntary_before
        counts["involuntary"] += involuntary - involuntary_before
    return dict(sorted(groups.items(), key=lambda item: -item[1]["voluntary"]))


def warm_videos(count: int) -> list[dict[str, object]]:
    """The first count Video-MME CI requests, as the served warm cell sends them."""
    return [
        {
            "messages": [{"role": "user", "content": sample.prompt or sample.question}],
            "videos": [sample.video_path],
        }
        for sample in load_videomme_samples(count, repo_id=VIDEOMME_CI)
    ]


def drain(
    scheduler: object, name: str, inputs: list[dict[str, object]]
) -> dict[str, object]:
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.perf_counter()
    for index, request_inputs in enumerate(inputs):
        request_id = f"{name}:{index}"
        scheduler.inbox.put(
            IncomingMessage(
                request_id=request_id,
                type="new_request",
                data=StagePayload(
                    request_id=request_id,
                    request=OmniRequest(inputs=request_inputs, params={}),
                    data={},
                ),
            )
        )
    hashes = {}
    for _ in inputs:
        message = scheduler.outbox.get(timeout=600)
        assert message.type == "result", repr(message.data)
        hashes[message.request_id.split(":")[1]] = tensor_hashes(message.data.data)
    wall_seconds = time.perf_counter() - started
    usage_after = resource.getrusage(resource.RUSAGE_SELF)
    cpu_seconds = (
        usage_after.ru_utime
        + usage_after.ru_stime
        - usage_before.ru_utime
        - usage_before.ru_stime
    )
    return {
        "requests": len(inputs),
        "requests_per_second": len(inputs) / wall_seconds,
        "cpu_ms_per_request": cpu_seconds / len(inputs) * 1e3,
        "hashes": hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--against",
        default="",
        help="another run's output: print, per modality, the requests whose hashes differ",
    )
    parser.add_argument(
        "--copies",
        type=int,
        default=None,
        help="processor copies the factory's preprocessor makes, in place of its own count (a tree with copies)",
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="collect and freeze the heap before the read pass, as a served stage is after its warmup",
    )
    parser.add_argument(
        "--time-calls",
        action="store_true",
        help="time each request's preprocess call, its HF processor call and its audio loads",
    )
    parser.add_argument(
        "--warm-videos",
        type=int,
        default=0,
        help="Video-MME CI requests sent at once before the passes, as the served warm cell sends videos",
    )
    parser.add_argument(
        "--lone-videos",
        type=int,
        default=0,
        help="Video-MME CI requests sent one at a time after the warm videos, each timed alone",
    )
    parser.add_argument(
        "--thread-stats",
        action="store_true",
        help="per thread group, threads and context switches over each modality's drain",
    )
    parser.add_argument(
        "--pool-intraop",
        default="",
        help="prefix=threads,...: the intra-op threads the stage's pool of that thread name prefix runs with, in place of its own (prep-frames, prep-media)",
    )
    parser.add_argument(
        "--align",
        default="",
        help="a path prefix the arms of a same-time pair share: each waits for the others before its videos and before each modality's drain",
    )
    parser.add_argument("--align-arms", type=int, default=2)
    args = parser.parse_args()
    if args.pool_intraop:
        override_pool_intraop(
            {
                prefix: int(threads)
                for prefix, threads in (
                    pair.split("=") for pair in args.pool_intraop.split(",")
                )
            }
        )
    else:
        pass
    call_clock = CallClock() if args.time_calls else None
    factory = qwen_stages.create_preprocessing_executor
    kwargs = {"max_seq_len": 32768}
    if args.limit is not None:
        assert "max_running_video_requests" in inspect.signature(factory).parameters
        kwargs["max_running_video_requests"] = args.limit
    else:
        pass
    if args.copies is not None:
        build_preprocessor = qwen_stages.Qwen3OmniPreprocessor
        qwen_stages.Qwen3OmniPreprocessor = (
            lambda **preprocessor_kwargs: build_preprocessor(
                **{**preprocessor_kwargs, "processor_copies": args.copies}
            )
        )
    else:
        pass
    scheduler = factory(MODEL, **kwargs)
    worker = threading.Thread(target=run_scheduler, args=(scheduler,), daemon=True)
    worker.start()
    inputs = backlogs()
    align(args.align, args.align_arms, "videos")
    warm = (
        drain(scheduler, "warm-videos", warm_videos(args.warm_videos))
        if args.warm_videos
        else None
    )
    lone = None
    if args.lone_videos:
        align(args.align, args.align_arms, "lone-videos")
        if call_clock is not None:
            call_clock.restart()
        else:
            pass
        lone_ms = [
            1e3
            / drain(scheduler, f"lone-video-{index}", [video])["requests_per_second"]
            for index, video in enumerate(warm_videos(args.lone_videos))
        ]
        lone = {
            "count": len(lone_ms),
            "median_ms": round(statistics.median(lone_ms), 1),
            "mean_ms": round(statistics.fmean(lone_ms), 1),
            **({} if call_clock is None else call_clock.totals(len(lone_ms))),
        }
    else:
        pass
    gc_clock = GcClock()
    passes = []
    for index in range(PASSES):
        if args.freeze and index == PASSES - 1:
            # note (ratish): the launcher collects and freezes every stage's heap once its warmup is served (freeze_serving_gc), so the read pass follows the same.
            gc.collect()
            gc.freeze()
        else:
            pass
        results = {}
        for name, items in inputs.items():
            align(args.align, args.align_arms, f"pass{index}-{name}")
            gc_clock.restart()
            if call_clock is not None:
                call_clock.restart()
            else:
                pass
            switches_before = thread_switches() if args.thread_stats else {}
            results[name] = {
                **drain(scheduler, f"pass{index}-{name}", items),
                **gc_clock.totals(),
                **({} if call_clock is None else call_clock.totals(len(items))),
                **(
                    {"threads": switch_counts(switches_before, thread_switches())}
                    if args.thread_stats
                    else {}
                ),
            }
        passes.append(results)
    scheduler.stop()
    record = {
        "scheduler": type(scheduler).__name__,
        "limit": args.limit,
        "copies": args.copies,
        "freeze": args.freeze,
        "pool_intraop": args.pool_intraop,
        "warm_videos": (
            None
            if warm is None
            else {
                "count": args.warm_videos,
                "requests_per_second": warm["requests_per_second"],
            }
        ),
        "lone_videos": lone,
        "cpus": len(os.sched_getaffinity(0)),
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "modalities": passes[-1],
    }
    Path(args.out).write_text(json.dumps(record), encoding="utf-8")
    print(
        json.dumps(
            {
                name: {key: value for key, value in result.items() if key != "hashes"}
                for name, result in record["modalities"].items()
            }
        ),
        flush=True,
    )
    if args.against:
        other = json.loads(Path(args.against).read_text(encoding="utf-8"))
        for name, result in record["modalities"].items():
            theirs = other["modalities"][name]["hashes"]
            differing = sum(
                1 for key, value in result["hashes"].items() if theirs.get(key) != value
            )
            print(
                f"{name}: {differing} of {len(result['hashes'])} requests differ",
                flush=True,
            )
    else:
        pass
    os._exit(0)


if __name__ == "__main__":
    main()
