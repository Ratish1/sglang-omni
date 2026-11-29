"""Qwen3-Omni verification loop for one arm: one server from a tree, then each cell's clients against it.

usage: python3 verify_loop.py --tree /workspace/dev --card 1 --port 25000 --out /data/v1129/m1/b1_dev
           --preset colocated [--serve-extra "..."] [--probe] --cells warm,speech_c16,speech_closed_beside_videos

A cell is a set of clients started together. Its foreground clients run to their end, and its background clients start
again whenever they finish until every foreground client has ended, so a load stays beside the measured one for the
whole window. Each client writes its benchmark output under <out>/<cell>/<client>[_pass<i>]. Per cell the loop records:

  window.json     start, end and each client's exit codes
  gpu.json        the card's used memory at its peak and each card process's, sampled every second (the card's use
                  before the server, the ballast alone on an H20 preset, is in startup.json)
  memory.json     each serving process's resident peak over the cell (restarted at the cell's start) and size at its end,
                  with its thread names
  log_scan.json   server log lines the cell added that report a failure: tracebacks, out of memory, retractions, errors
  health          whether /health answered after the cell; a server that stopped ends the loop

Presets: colocated is examples/configs/qwen3_omni_colocated_h200.yaml with 32K contexts; colocated_h20 is the H20 colocated
config's bytes on an H200 (qwen3_omni_colocated_h20_on_h200.yaml), with ballast.py holding the card to an H20's free
memory before the server starts. Both arms of a pair take the same preset, cells and arrival seeds.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import baseline
import httpx

KIT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
CONTEXT_32K = (
    "--preprocessing.factory.max_seq_len 32768 --thinker.factory.max_seq_len 32768"
)
PRESETS = {
    "colocated": ("omni_colocated", CONTEXT_32K),
    "colocated_h20": ("omni_colocated_h20_on_h200", ""),
}
H20_FREE_MIB = 97871
VIDEO_SETTINGS = (
    "--video-fps",
    "2",
    "--video-max-frames",
    "128",
    "--video-max-pixels",
    "401408",
)
ARRIVAL_SEEDS = {"OMNI_ARRIVAL_SEED": "3451", "OMNI_VIDEO_ARRIVAL_SEED": "7"}
CLIENT_TIMEOUT_S = 7200.0
GPU_SAMPLE_S = 1.0
LOG_PATTERNS = {
    "traceback": re.compile(r"Traceback \(most recent call last\)"),
    "out_of_memory": re.compile(r"out of memory|OutOfMemoryError", re.IGNORECASE),
    "retract": re.compile(r"Retract requests"),
    "error": re.compile(r"\bERROR\b"),
    "failed": re.compile(r"\bfailed\b", re.IGNORECASE),
}
LOG_EXAMPLES = 5


@dataclass(frozen=True)
class Client:
    """One benchmark client of a cell: its name, its command for a port and output directory, and whether it runs again
    until the cell's foreground clients end."""

    name: str
    command: Callable[[int, Path], list[str]]
    background: bool = False


def speech(
    load: int,
    *,
    rate: float | None = None,
    max_samples: int | None = None,
    background: bool = False,
) -> Client:
    """SeedTTS EN with voice cloning, streamed, each chunk's audio length and the playback underrun recorded."""

    def command(port: int, out: Path) -> list[str]:
        return [
            sys.executable,
            str(KIT / "omni_seedtts_chunks.py"),
            "--host",
            HOST,
            "--port",
            str(port),
            "--generate-only",
            "--stream",
            "--voice-clone",
            "--lang",
            "en",
            "--warmup",
            "0" if background else "1",
            "--max-concurrency",
            str(load),
            *(["--request-rate", str(rate)] if rate is not None else []),
            *(["--max-samples", str(max_samples)] if max_samples is not None else []),
            "--output-dir",
            str(out),
            "--disable-tqdm",
        ]

    return Client("speech", command, background)


def videomme(
    load: int,
    *,
    rate: float | None = None,
    audio_output: bool = False,
    max_samples: int | None = None,
    background: bool = False,
) -> Client:
    """The Video-MME CI sample at the CI's video settings, text output or speech output."""

    def command(port: int, out: Path) -> list[str]:
        return [
            sys.executable,
            str(KIT / "videomme_speed.py"),
            "--host",
            HOST,
            "--port",
            str(port),
            "--repo-id",
            "zhaochenyang20/Video_MME_ci",
            *VIDEO_SETTINGS,
            *(["--enable-audio"] if audio_output else []),
            "--max-tokens",
            "256",
            "--timeout-s",
            "500",
            "--warmup",
            "0" if background else "1",
            "--max-concurrency",
            str(load),
            *(["--request-rate", str(rate)] if rate is not None else []),
            *(["--max-samples", str(max_samples)] if max_samples is not None else []),
            "--output-dir",
            str(out),
            "--disable-tqdm",
        ]

    return Client(
        "videomme_talker" if audio_output else "videomme", command, background
    )


def videoamme(load: int, *, background: bool = False) -> Client:
    """The Video-AMME CI sample, each video with its sound track, text output."""

    def command(port: int, out: Path) -> list[str]:
        return [
            sys.executable,
            "-m",
            "benchmarks.eval.benchmark_omni_videoamme",
            "--host",
            HOST,
            "--port",
            str(port),
            "--repo-id",
            "zhaochenyang20/Video_AMME_ci",
            "--max-samples",
            "50",
            *VIDEO_SETTINGS,
            "--timeout-s",
            "500",
            "--warmup",
            "0" if background else "1",
            "--max-concurrency",
            str(load),
            "--output-dir",
            str(out),
            "--disable-tqdm",
        ]

    return Client("videoamme", command, background)


def mmsu(
    load: int, *, max_samples: int | None = None, background: bool = False
) -> Client:
    """MMSU, audio in, text out, the CI's arguments; the full set unless max_samples."""

    def command(port: int, out: Path) -> list[str]:
        return [
            sys.executable,
            "-m",
            "benchmarks.eval.benchmark_omni_mmsu",
            "--host",
            HOST,
            "--port",
            str(port),
            "--repo-id",
            "ddwang2000/MMSU",
            "--modalities",
            "text",
            "--max-tokens",
            "32",
            "--temperature",
            "0.0",
            "--warmup",
            "0" if background else "1",
            "--max-concurrency",
            str(load),
            "--timeout-s",
            "300",
            *(["--max-samples", str(max_samples)] if max_samples is not None else []),
            "--output-dir",
            str(out),
            "--disable-tqdm",
        ]

    return Client("mmsu", command, background)


def mmmu(
    load: int, *, max_samples: int | None = None, background: bool = False
) -> Client:
    """MMMU validation, image in, text out, the benchmark's defaults; all of it unless max_samples."""

    def command(port: int, out: Path) -> list[str]:
        return [
            sys.executable,
            "-m",
            "benchmarks.eval.benchmark_omni_mmmu",
            "--host",
            HOST,
            "--port",
            str(port),
            "--warmup",
            "0" if background else "1",
            "--max-concurrency",
            str(load),
            *(["--max-samples", str(max_samples)] if max_samples is not None else []),
            "--output-dir",
            str(out),
            "--disable-tqdm",
        ]

    return Client("mmmu", command, background)


def failure_paths() -> Client:
    """Video requests the client drops mid-flight, videos that cannot load, then normal videos (failure_paths.py)."""

    def command(port: int, out: Path) -> list[str]:
        return [
            sys.executable,
            str(KIT / "failure_paths.py"),
            "--port",
            str(port),
            "--out",
            str(out),
        ]

    return Client("failures", command)


CELLS: dict[str, tuple[Client, ...]] = {
    "warm": (speech(16, max_samples=64), videomme(8, max_samples=16)),
    "speech_c16": (speech(16),),
    "speech_c64": (speech(64),),
    "speech_open_beside_video": (
        speech(64, rate=8),
        videomme(8, rate=1, background=True),
    ),
    "speech_closed_beside_videos": (speech(16), videomme(8, background=True)),
    "videomme_c16": (videomme(16),),
    "videomme_talker_c16": (videomme(16, audio_output=True),),
    "videoamme_c16": (videoamme(16),),
    "mmsu_c64": (mmsu(64),),
    "mmmu_c64": (mmmu(64),),
    "image_beside_videos": (mmmu(16, max_samples=300), videomme(8, background=True)),
    "audio_beside_videos": (mmsu(16, max_samples=1000), videomme(8, background=True)),
    "mixed": (
        speech(8),
        mmmu(4, max_samples=100, background=True),
        mmsu(4, max_samples=500, background=True),
        videoamme(4, background=True),
    ),
    "failures": (failure_paths(),),
}


def card_used_mib(card: int) -> int:
    return int(
        subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(card),
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )


def card_process_mib() -> dict[str, int]:
    listing = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    used = {}
    for line in listing.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 2 and fields[1].isdigit():
            used[fields[0]] = int(fields[1])
        else:
            pass
    return used


class GpuPeaks:
    """The card's used memory and each card process's, sampled every GPU_SAMPLE_S on a thread, kept at their peaks."""

    def __init__(self, card: int) -> None:
        self.card = card
        self.card_peak_mib = 0
        self.process_peak_mib: dict[str, int] = {}
        self.stopped = threading.Event()
        self.thread = threading.Thread(
            target=self.sample, name="gpu-peaks", daemon=True
        )
        self.thread.start()

    def sample(self) -> None:
        while not self.stopped.is_set():
            self.card_peak_mib = max(self.card_peak_mib, card_used_mib(self.card))
            for pid, used in card_process_mib().items():
                self.process_peak_mib[pid] = max(
                    self.process_peak_mib.get(pid, 0), used
                )
            self.stopped.wait(GPU_SAMPLE_S)

    def stop(self) -> dict[str, object]:
        self.stopped.set()
        self.thread.join()
        return {
            "card_peak_mib": self.card_peak_mib,
            "process_peak_mib": self.process_peak_mib,
        }


def scan_log(log: Path, start: int, end: int) -> dict[str, object]:
    """Failure lines the server log gained between two byte offsets: a count and the first lines of each pattern."""
    with open(log, "rb") as source:
        source.seek(start)
        text = source.read(end - start).decode(errors="replace")
    scan: dict[str, object] = {}
    for name, pattern in LOG_PATTERNS.items():
        lines = [line for line in text.splitlines() if pattern.search(line)]
        scan[name] = {"count": len(lines), "examples": lines[:LOG_EXAMPLES]}
    return scan


def healthy(port: int) -> bool:
    try:
        return (
            httpx.get(
                f"http://{HOST}:{port}/health", timeout=10, trust_env=False
            ).status_code
            == 200
        )
    except httpx.HTTPError:
        return False


def start_client(
    client: Client, port: int, out: Path, tree: Path, env: dict[str, str]
) -> subprocess.Popen:
    out.mkdir(parents=True, exist_ok=True)
    command = client.command(port, out)
    (out / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    with open(out / "client.log", "w", encoding="utf-8") as client_log:
        return subprocess.Popen(
            command,
            cwd=tree,
            env=env,
            stdout=client_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def stop_client(process: subprocess.Popen) -> int:
    """End a background client's process group, returning its exit code."""
    if process.poll() is None:
        try:
            os.killpg(process.pid, 15)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, 9)
            process.wait()
    else:
        pass
    return process.returncode


def run_cell(
    name: str,
    clients: tuple[Client, ...],
    *,
    server: subprocess.Popen,
    port: int,
    card: int,
    tree: Path,
    out: Path,
    serve_log: Path,
    env: dict[str, str],
    events: bool,
) -> bool:
    """Run one cell to the end of its foreground clients; returns whether the server still answers."""
    cell_out = out / name
    cell_out.mkdir(parents=True, exist_ok=True)
    log_start = serve_log.stat().st_size
    baseline.restart_peak_memory(server.pid)
    if events:
        baseline.post(
            port,
            "/start_request_profile",
            {
                "run_id": name,
                "event_dir": str(cell_out / "events"),
                "event_buffer_capacity": baseline.EVENT_BUFFER_CAPACITY,
            },
        )
    else:
        pass
    gpu = GpuPeaks(card)
    started = time.time()
    foreground = {
        client.name: start_client(client, port, cell_out / client.name, tree, env)
        for client in clients
        if not client.background
    }
    background = {
        client.name: [
            client,
            0,
            start_client(client, port, cell_out / f"{client.name}_pass0", tree, env),
        ]
        for client in clients
        if client.background
    }
    exit_codes: dict[str, object] = {}
    deadline = time.monotonic() + CLIENT_TIMEOUT_S
    while any(process.poll() is None for process in foreground.values()):
        if time.monotonic() > deadline or server.poll() is not None:
            for process in foreground.values():
                stop_client(process)
            break
        else:
            pass
        for client_name, entry in background.items():
            client, passes, process = entry
            if process.poll() is not None:
                exit_codes.setdefault(f"{client_name}_passes", []).append(
                    process.returncode
                )
                entry[1] = passes + 1
                entry[2] = start_client(
                    client,
                    port,
                    cell_out / f"{client_name}_pass{passes + 1}",
                    tree,
                    env,
                )
            else:
                pass
        time.sleep(1.0)
    ended = time.time()
    for client_name, process in foreground.items():
        exit_codes[client_name] = process.returncode
    for client_name, (_, passes, process) in background.items():
        exit_codes[f"{client_name}_stopped_pass{passes}"] = stop_client(process)
    if events and server.poll() is None:
        baseline.post(port, "/stop_request_profile", {"run_id": name})
        # note (ratish): each process writes its events at idle priority and its status file last, so the next cell's load would delay them.
        flush_deadline = time.monotonic() + baseline.EVENT_FLUSH_TIMEOUT_S
        events_dir = cell_out / "events"
        while time.monotonic() < flush_deadline and len(
            list(events_dir.glob("run_status_*.json"))
        ) < len(list(events_dir.glob("events_*.jsonl"))):
            time.sleep(1.0)
    else:
        pass
    (cell_out / "gpu.json").write_text(json.dumps(gpu.stop()), encoding="utf-8")
    (cell_out / "memory.json").write_text(
        json.dumps(baseline.process_memory(server.pid)), encoding="utf-8"
    )
    alive = server.poll() is None and healthy(port)
    (cell_out / "window.json").write_text(
        json.dumps(
            {
                "start": started,
                "end": ended,
                "exit_codes": exit_codes,
                "healthy_after": alive,
            }
        ),
        encoding="utf-8",
    )
    (cell_out / "log_scan.json").write_text(
        json.dumps(scan_log(serve_log, log_start, serve_log.stat().st_size)),
        encoding="utf-8",
    )
    with open(out / "progress.txt", "a", encoding="utf-8") as progress:
        progress.write(
            f"{time.strftime('%H:%M:%S')} {name} {ended - started:.0f}s exit {exit_codes} healthy {alive}\n"
        )
    return alive


def hold_h20_memory(card: int, out: Path) -> subprocess.Popen:
    """Start ballast.py on the card and wait until it holds the card to an H20's free memory."""
    ready = out / "ballast.txt"
    with open(out / "ballast.log", "w", encoding="utf-8") as ballast_log:
        ballast = subprocess.Popen(
            [
                sys.executable,
                str(KIT / "ballast.py"),
                "--card",
                str(card),
                "--free-mib",
                str(H20_FREE_MIB),
                "--ready-file",
                str(ready),
            ],
            stdout=ballast_log,
            stderr=subprocess.STDOUT,
        )
    while not (ready.exists() and ready.stat().st_size > 0):
        if ballast.poll() is not None:
            raise RuntimeError(
                f"ballast on card {card} exited with {ballast.returncode}"
            )
        else:
            pass
        time.sleep(1.0)
    return ballast


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", required=True)
    parser.add_argument("--card", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--preset", required=True, choices=sorted(PRESETS))
    parser.add_argument("--cells", required=True)
    parser.add_argument("--serve-extra", default="")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="boot with hop_probe; set its OMNI_HOP_PROBE_* switches in the environment",
    )
    parser.add_argument(
        "--events",
        action="store_true",
        help="record every cell's request events into <cell>/events (/start_request_profile)",
    )
    args = parser.parse_args()
    cells = args.cells.split(",")
    unknown = [cell for cell in cells if cell not in CELLS]
    if unknown:
        raise SystemExit(f"unknown cells {unknown}, known {sorted(CELLS)}")
    else:
        pass
    tree, out = Path(args.tree), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, preset_extra = PRESETS[args.preset]
    spec = baseline.MODELS[model]
    server_env = dict(os.environ, PYTHONPATH=str(tree), SGLANG_OMNI_STRICT_PORT="1")
    if args.probe:
        (out / "probe").mkdir(exist_ok=True)
        server_env.update(
            PYTHONPATH=f"{KIT / 'hop_probe'}:{tree}",
            OMNI_HOP_PROBE=str(out / "probe" / "p"),
        )
    else:
        pass
    client_env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(tree), **ARRIVAL_SEEDS
    )
    serve = [
        sys.executable,
        "-m",
        "sglang_omni.cli",
        "serve",
        "--model-path",
        spec["path"],
        "--config",
        spec["config"],
        "--host",
        HOST,
        "--port",
        str(args.port),
        *shlex.split(spec["placement"].format(card=args.card)),
        *shlex.split(preset_extra),
        *shlex.split(args.serve_extra),
    ]
    identity = subprocess.run(
        "git rev-parse HEAD HEAD:sglang_omni; git diff --quiet HEAD -- sglang_omni || echo WORKING_TREE_DIRTY",
        shell=True,
        cwd=tree,
        capture_output=True,
        text=True,
    ).stdout
    ballast = (
        hold_h20_memory(args.card, out) if args.preset == "colocated_h20" else None
    )
    before_server_mib = card_used_mib(args.card)
    (out / "identity.txt").write_text(
        f"tree {tree}\n{identity}serve {shlex.join(serve)}\npythonpath {server_env['PYTHONPATH']}\n"
        f"card used before the server {before_server_mib} MiB\nloadavg {os.getloadavg()}\n",
        encoding="utf-8",
    )
    serve_log = out / "serve.log"
    spawned = time.monotonic()
    with open(serve_log, "w", encoding="utf-8") as log:
        server = subprocess.Popen(
            serve,
            cwd=tree,
            env=server_env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (out / "server.pgid").write_text(f"{server.pid}\n", encoding="utf-8")
    try:
        baseline.wait_healthy(args.port, server)
        (out / "startup.json").write_text(
            json.dumps(
                {
                    "startup_s": time.monotonic() - spawned,
                    "card_used_before_server_mib": before_server_mib,
                    "card_used_healthy_mib": card_used_mib(args.card),
                }
            ),
            encoding="utf-8",
        )
        for cell in cells:
            if not run_cell(
                cell,
                CELLS[cell],
                server=server,
                port=args.port,
                card=args.card,
                tree=tree,
                out=out,
                serve_log=serve_log,
                env=client_env,
                events=args.events,
            ):
                break
            else:
                pass
    finally:
        baseline.stop_group(server)
        if ballast is not None:
            ballast.terminate()
            ballast.wait()
        else:
            pass
        with open(out / "progress.txt", "a", encoding="utf-8") as progress:
            progress.write(
                f"{time.strftime('%H:%M:%S')} done, group left {baseline.group_pids(server.pid)}\n"
            )


if __name__ == "__main__":
    main()
