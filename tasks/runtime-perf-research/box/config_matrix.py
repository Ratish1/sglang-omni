"""The Qwen3-Omni preprocessing stage every launch form builds, CPU only, through the resolution serve uses.

usage: PYTHONPATH=<tree> python3 config_matrix.py --out <tree>.json

Sources: the model path alone, each variant (session, text, speech, speech-colocated), --text-only, every
examples/configs/qwen3_omni*.yaml and examples/qwen3_omni/*.yaml (the session profiles) of the tree, the colocated H200 config with the dotted CLI flags a user passes for the
preprocessing limits across their input domain (0, 1, a stage-size value, more than the CPUs, negative, fractional,
boolean and empty strings), and a YAML file setting them. Each source goes through sglang_omni.cli.config.resolve_sources
(ConfigManager.merge_config's patch set and resolver) and sglang_omni.config.runtime.resolve_stage_factory_args (the
worker's kwargs), then the factory itself. Per source: the factory kwargs, the scheduler class, the video request,
request, media, frame and decode thread counts, the processor copies made, or the error the build raised.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import traceback
from pathlib import Path

import torch

from sglang_omni.cli.config import resolve_sources
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.utils.cpu import effective_cpu_count
from sglang_omni.utils.imports import import_string

MODEL_PATH = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
COLOCATED = "examples/configs/qwen3_omni_colocated_h200.yaml"
LIMIT_VALUES = ("0", "1", "4", "16", "100000", "-1", "2.5", "true", "")
CONCURRENCY_VALUES = ("1", "4", "0")


def pool_workers(executor: object) -> int | None:
    return getattr(executor, "_max_workers", None)


def pool_intraop_threads(executor: object) -> int | None:
    """The torch intra-op threads a task on the pool runs with, or None for no pool."""
    submit = getattr(executor, "submit", None)
    return None if submit is None else submit(torch.get_num_threads).result()


def copies(processors: object) -> int | None:
    return None if processors is None else processors.copies.qsize()


def describe(scheduler: object) -> dict[str, object]:
    preprocessor = getattr(scheduler, "preprocessor", None) or getattr(
        getattr(scheduler, "hooks", None), "preprocessor", None
    )
    request_processors = getattr(preprocessor, "request_processors", None)
    frame_pool = getattr(scheduler, "frame_pool", None)
    lane_pools = {
        "video_request": getattr(scheduler, "video_executor", None),
        "media": getattr(scheduler, "media_executor", None),
        "frame": getattr(frame_pool, "frame_executor", None),
        "decode": getattr(frame_pool, "decode_executor", None),
    }
    return {
        "stage_cpus": effective_cpu_count(),
        "request_processor_copies": copies(
            request_processors
            if request_processors is not None
            else getattr(preprocessor, "thread_processors", None)
        ),
        "video_lane_processor_copies": copies(
            getattr(preprocessor, "video_lane_processors", None)
        ),
        "intraop_threads": {
            name: pool_intraop_threads(executor)
            for name, executor in lane_pools.items()
        },
        "scheduler": type(scheduler).__name__,
        "max_concurrency": getattr(scheduler, "max_concurrency", None),
        "video_request_threads": pool_workers(
            getattr(scheduler, "video_executor", None)
        ),
        "request_threads": pool_workers(getattr(scheduler, "request_executor", None)),
        "media_threads": pool_workers(getattr(scheduler, "media_executor", None)),
        "frame_threads": pool_workers(getattr(frame_pool, "frame_executor", None)),
        "decode_threads": pool_workers(getattr(frame_pool, "decode_executor", None)),
        "video_decode_threads": getattr(preprocessor, "video_decode_threads", None),
    }


def stop(scheduler: object) -> None:
    shut_down_threads = getattr(scheduler, "shut_down_threads", None)
    if shut_down_threads is not None:
        shut_down_threads()
    else:
        pass


def build(
    *, config_file: str | None, variant: str | None, text_only: bool, argv: list[str]
) -> dict[str, object]:
    try:
        resolution = resolve_sources(
            model_path=MODEL_PATH,
            config_file=config_file,
            text_only=text_only,
            variant=variant,
            mem_fraction_static=None,
            argv=argv,
        )
        config = resolution.resolved.config
        stage = next(stage for stage in config.stages if stage.name == "preprocessing")
        kwargs = resolve_stage_factory_args(stage, config)
        scheduler = import_string(stage.factory_path)(**kwargs)
    except BaseException as exc:  # noqa: BLE001  # a source's failure is its row
        return {
            "error": f"{type(exc).__name__}: {exc}",
            "where": traceback.format_exc().splitlines()[-3:],
        }
    try:
        return {
            "factory": stage.factory_path,
            "kwargs": {key: repr(value) for key, value in kwargs.items()},
            **describe(scheduler),
        }
    finally:
        stop(scheduler)


def sources(tree: Path, scratch: Path) -> dict[str, dict[str, object]]:
    listed: dict[str, dict[str, object]] = {
        "model path": {
            "config_file": None,
            "variant": None,
            "text_only": False,
            "argv": [],
        },
        "--text-only": {
            "config_file": None,
            "variant": None,
            "text_only": True,
            "argv": [],
        },
    }
    for variant in ("session", "text", "speech", "speech-colocated"):
        listed[f"--variant {variant}"] = {
            "config_file": None,
            "variant": variant,
            "text_only": False,
            "argv": [],
        }
    for config_file in [
        *sorted((tree / "examples" / "configs").glob("qwen3_omni*.yaml")),
        *sorted((tree / "examples" / "qwen3_omni").glob("*.yaml")),
    ]:
        listed[str(config_file.relative_to(tree))] = {
            "config_file": str(config_file),
            "variant": None,
            "text_only": False,
            "argv": [],
        }
    for value in LIMIT_VALUES:
        listed[
            f"colocated --preprocessing.factory.max_running_video_requests {value!r}"
        ] = {
            "config_file": str(tree / COLOCATED),
            "variant": None,
            "text_only": False,
            "argv": ["--preprocessing.factory.max_running_video_requests", value],
        }
    for value in CONCURRENCY_VALUES:
        listed[f"colocated --preprocessing.factory.max_concurrency {value!r}"] = {
            "config_file": str(tree / COLOCATED),
            "variant": None,
            "text_only": False,
            "argv": ["--preprocessing.factory.max_concurrency", value],
        }
    listed["colocated limit 0 with max_concurrency 4"] = {
        "config_file": str(tree / COLOCATED),
        "variant": None,
        "text_only": False,
        "argv": [
            "--preprocessing.factory.max_running_video_requests",
            "0",
            "--preprocessing.factory.max_concurrency",
            "4",
        ],
    }
    # note (ratish): the colocated file ends inside its stages mapping, so a preprocessing entry appended there is one more stage key.
    overlay = scratch / "colocated_limits.yaml"
    overlay.write_text(
        (tree / COLOCATED).read_text(encoding="utf-8").rstrip("\n")
        + "\n  preprocessing:\n    factory:\n      max_running_video_requests: 4\n      max_concurrency: 2\n",
        encoding="utf-8",
    )
    listed["colocated yaml with limits 4 and max_concurrency 2"] = {
        "config_file": str(overlay),
        "variant": None,
        "text_only": False,
        "argv": [],
    }
    return listed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--tree", default=".")
    args = parser.parse_args()
    tree = Path(args.tree).resolve()
    rows = {}
    with tempfile.TemporaryDirectory() as scratch:
        for name, source in sources(tree, Path(scratch)).items():
            rows[name] = build(**source)
            print(f"{name}: {json.dumps(rows[name])[:400]}", flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
