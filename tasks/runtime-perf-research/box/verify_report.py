"""The verification loop's pairs as one table per cell: each arm's value in every block and the second arm's change.

usage: python3 verify_report.py /data/v1129/m1 --arms main,dev [--blocks 2]

Reads <root>/b<block>_<arm>/<cell>/ as verify_loop.py wrote them. Rows per foreground client: speech (QPS, RTF,
latency, first audio, inter chunk gaps, streams with an underrun and the worst underrun, failed requests), video, audio
and image benchmarks (accuracy, failed, QPS, latency), the failure paths (texts per video form, unloadable answers,
dropped requests, the requests after them); per background client its completed passes; per cell the card's peak
less its use before the server, the preprocessing process's resident peak and the server log's failure lines. Each
block compares the second arm with the first at the same time, so a row is marked "worse" when the second arm is
worse in every block, and "better" when it is better in every block. Accuracy moves with batch composition inside a
band, so its mark is read against the arms' spread, not alone.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path

RESULT_FILES = {
    "speech": "speed_results.json",
    "videomme": "videomme_results.json",
    "videomme_talker": "videomme_results.json",
    "videoamme": "videoamme_results.json",
    "mmsu": "mmsu_results.json",
    "mmmu": "mmmu_results.json",
    "failures": "result.json",
}
PREPROCESSING_THREADS = ("media-decode", "prep-")
LOG_ROWS = ("traceback", "out_of_memory", "retract", "error")
HIGHER_IS_BETTER = {"QPS", "accuracy", "answered after", "forms agreeing"}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def first(source: dict, *names: str) -> object:
    for name in names:
        if source.get(name) is not None:
            return source[name]
        else:
            pass
    return None


def speech_rows(result: dict) -> dict[str, float | None]:
    summary = result.get("summary", {})
    done = [
        request
        for request in result.get("per_request", [])
        if request.get("is_success")
    ]
    underruns = [request.get("max_playback_underrun_s") or 0.0 for request in done]

    def ms(key: str) -> float | None:
        return None if summary.get(key) is None else summary[key] * 1e3

    return {
        "QPS": summary.get("throughput_qps"),
        "RTF mean": summary.get("rtf_mean"),
        "latency median (ms)": ms("latency_median_s"),
        "latency p99 (ms)": ms("latency_p99_s"),
        "first audio mean (ms)": ms("audio_ttfp_mean_s"),
        "first audio p99 (ms)": ms("audio_ttfp_p99_s"),
        "inter chunk mean (ms)": ms("inter_chunk_mean_s"),
        "inter chunk p99 (ms)": ms("inter_chunk_p99_s"),
        "streams underrun": float(sum(1 for underrun in underruns if underrun > 0)),
        "worst underrun (ms)": max(underruns, default=0.0) * 1e3,
        "failed": summary.get("failed_requests"),
    }


def benchmark_rows(result: dict) -> dict[str, float | None]:
    summary = result.get("summary", {})
    speed = result.get("speed") or result.get("speed_metrics") or {}
    return {
        "accuracy": first(summary, "accuracy", "overall_accuracy", "micro_accuracy"),
        "failed": first(summary, "failed", "failed_samples"),
        "QPS": speed.get("throughput_qps"),
        "latency mean (ms)": (
            None
            if speed.get("latency_mean_s") is None
            else speed["latency_mean_s"] * 1e3
        ),
        "latency p99 (ms)": (
            None if speed.get("latency_p99_s") is None else speed["latency_p99_s"] * 1e3
        ),
    }


def failure_rows(result: dict) -> dict[str, float | None]:
    if not result:
        return {}
    else:
        pass
    texts = [
        outcome.get("text")
        for outcomes in result["forms"].values()
        for outcome in outcomes
    ]
    after = result["after"]
    answered = [outcome for outcome in after if outcome.get("status") == 200]
    return {
        "forms agreeing": float(
            sum(1 for text in texts if text is not None and text == texts[0])
        ),
        "unloadable answered 200": float(
            sum(1 for outcome in result["unloadable"] if outcome.get("status") == 200)
        ),
        "unloadable unanswered": float(
            sum(1 for outcome in result["unloadable"] if outcome.get("status") is None)
        ),
        "dropped": float(
            sum(1 for outcome in result["dropped"] if "dropped_after_s" in outcome)
        ),
        "answered after": float(len(answered)),
        "after latency mean (ms)": (
            statistics.fmean(outcome["latency_s"] for outcome in answered) * 1e3
            if answered
            else None
        ),
        "after wall (s)": result.get("after_wall_s"),
    }


ROWS: dict[str, Callable[[dict], dict[str, float | None]]] = {
    "speech": speech_rows,
    "failures": failure_rows,
}


def client_rows(client_dir: Path, client: str) -> dict[str, float | None]:
    result = load(client_dir / RESULT_FILES[client])
    return ROWS.get(client, benchmark_rows)(result) if result else {}


def background_rows(cell_dir: Path, client: str) -> dict[str, float | None]:
    """A background client's completed passes: their count and mean QPS and latency."""
    passes = [
        rows
        for pass_dir in sorted(cell_dir.glob(f"{client}_pass*"))
        if (rows := client_rows(pass_dir, client)) and rows.get("QPS")
    ]
    if not passes:
        return {"passes completed": 0.0}
    else:
        pass
    return {
        "passes completed": float(len(passes)),
        **{
            f"{name} (passes mean)": statistics.fmean(rows[name] for rows in passes)
            for name in ("QPS", "latency mean (ms)")
            if all(rows.get(name) is not None for rows in passes)
        },
    }


def cell_rows(arm_dir: Path, cell: str) -> dict[str, float | None]:
    cell_dir = arm_dir / cell
    if not cell_dir.is_dir():
        return {}
    else:
        pass
    rows: dict[str, float | None] = {}
    clients = sorted(
        path.name
        for path in cell_dir.iterdir()
        if path.is_dir() and path.name in RESULT_FILES
    )
    for client in clients:
        for name, value in client_rows(cell_dir / client, client).items():
            rows[f"{client}: {name}"] = value
    background = sorted(
        {
            path.name.rsplit("_pass", 1)[0]
            for path in cell_dir.iterdir()
            if path.is_dir() and "_pass" in path.name
        }
    )
    for client in background:
        for name, value in background_rows(cell_dir, client).items():
            rows[f"{client} beside: {name}"] = value
    gpu = load(cell_dir / "gpu.json")
    startup = load(arm_dir / "startup.json")
    if gpu and startup:
        rows["card peak less before server (MiB)"] = float(
            gpu["card_peak_mib"] - startup["card_used_before_server_mib"]
        )
    else:
        pass
    memory = load(cell_dir / "memory.json")
    preprocessing = [
        process["peak_mib"]
        for process in memory.values()
        if any(name.startswith(PREPROCESSING_THREADS) for name in process["threads"])
    ]
    if preprocessing:
        rows["preprocessing host peak (MiB)"] = max(preprocessing)
    else:
        pass
    scan = load(cell_dir / "log_scan.json")
    for name in LOG_ROWS:
        if name in scan:
            rows[f"log {name} lines"] = float(scan[name]["count"])
        else:
            pass
    window = load(cell_dir / "window.json")
    if window:
        rows["healthy after"] = 1.0 if window.get("healthy_after") else 0.0
        rows["cell seconds"] = window["end"] - window["start"]
    else:
        pass
    return rows


def higher_is_better(name: str) -> bool:
    return any(name.split(": ")[-1].startswith(metric) for metric in HIGHER_IS_BETTER)


def mark(name: str, pairs: list[tuple[float, float]]) -> str:
    """Second arm against the first, block by block."""
    # note (ratish): a background client completes passes for as long as the foreground runs, so its count follows the window, not the arm.
    if not pairs or name.endswith(
        ("cell seconds", "healthy after", "passes completed")
    ):
        return ""
    else:
        pass
    sign = 1.0 if higher_is_better(name) else -1.0
    better = [sign * (second - first_value) > 0 for first_value, second in pairs]
    worse = [sign * (second - first_value) < 0 for first_value, second in pairs]
    if all(worse):
        return "worse"
    elif all(better):
        return "better"
    else:
        return ""


def show(value: float | None) -> str:
    if value is None:
        return "-"
    elif abs(value) >= 100:
        return f"{value:.0f}"
    else:
        return f"{value:.3g}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--arms", required=True)
    parser.add_argument("--blocks", type=int, default=2)
    args = parser.parse_args()
    root = Path(args.root)
    first_arm, second_arm = args.arms.split(",")
    blocks = range(1, args.blocks + 1)
    cells = sorted(
        {
            path.name
            for block in blocks
            for arm in (first_arm, second_arm)
            for path in (root / f"b{block}_{arm}").glob("*")
            if (path / "window.json").exists()
        }
    )
    for cell in cells:
        per_block = {
            block: {
                arm: cell_rows(root / f"b{block}_{arm}", cell)
                for arm in (first_arm, second_arm)
            }
            for block in blocks
        }
        names = list(
            dict.fromkeys(
                name
                for block in blocks
                for arm in (first_arm, second_arm)
                for name in per_block[block][arm]
            )
        )
        print(f"\n## {cell}\n")
        print(f"| row | {first_arm} | {second_arm} | change of means | every block |")
        print("|---|---|---|---|---|")
        for name in names:
            values = {
                arm: [per_block[block][arm].get(name) for block in blocks]
                for arm in (first_arm, second_arm)
            }
            pairs = [
                (a, b)
                for a, b in zip(values[first_arm], values[second_arm])
                if a is not None and b is not None
            ]
            if pairs and statistics.fmean(a for a, _ in pairs) != 0:
                change = f"{100 * (statistics.fmean(b for _, b in pairs) / statistics.fmean(a for a, _ in pairs) - 1):+.1f} %"
            else:
                change = "-"
            print(
                f"| {name} | {' / '.join(show(v) for v in values[first_arm])} | "
                f"{' / '.join(show(v) for v in values[second_arm])} | {change} | {mark(name, pairs)} |"
            )


if __name__ == "__main__":
    main()
