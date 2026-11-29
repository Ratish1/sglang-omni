"""Two arms of the verification loop at the same time on two cards, then on the other cards, then their report.

usage: python3 verify_pair.py --out /data/v1129/m1 --arm main=/workspace/main --arm dev=/workspace/dev
           --preset colocated --cells warm,speech_c16,... [--extra dev="--preprocessing.factory.max_concurrency 4"]
           [--blocks 2] [--probe]

Block 1 serves the first arm on card 0 and the second on card 1; block 2 swaps them, so each arm meets the other on both
cards and a lean that follows the card shows as one. Each arm runs verify_loop.py under taskset on its card's CPUs
(--cpus-card0, --cpus-card1, node-0001's two halves by default), its server and clients alike. A block's arms start
together, and the next block starts when both have ended. Ports are 21000 + 4000 x card + 200 x block, each with the
port 100 above it free, outside 29500 to 29899 and below 32768. After the last block verify_report.py reads them all
into <out>/report.txt.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

KIT = Path(__file__).resolve().parent


def named(values: list[str], flag: str) -> dict[str, str]:
    pairs = {}
    for value in values:
        name, separator, rest = value.partition("=")
        if not separator or not name:
            raise SystemExit(f"{flag} takes NAME=VALUE, got {value!r}")
        else:
            pairs[name] = rest
    return pairs


def port_of(card: int, block: int) -> int:
    port = 21000 + 4000 * card + 200 * block
    if 29500 <= port <= 29899 or 29500 <= port + 100 <= 29899 or port + 100 >= 32768:
        raise SystemExit(f"port {port} or {port + 100} falls in a reserved range")
    else:
        return port


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--arm", action="append", required=True)
    parser.add_argument("--extra", action="append", default=[])
    parser.add_argument("--preset", required=True)
    parser.add_argument("--cells", required=True)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--events", action="store_true")
    parser.add_argument("--cpus-card0", default="0-55,112-167")
    parser.add_argument("--cpus-card1", default="56-111,168-223")
    args = parser.parse_args()
    arms = named(args.arm, "--arm")
    extras = named(args.extra, "--extra")
    if len(arms) != 2:
        raise SystemExit(f"two arms, got {sorted(arms)}")
    else:
        pass
    names = list(arms)
    cpus = (args.cpus_card0, args.cpus_card1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for block in range(1, args.blocks + 1):
        order = names if block % 2 == 1 else names[::-1]
        processes = []
        for card, name in enumerate(order):
            arm_out = out / f"b{block}_{name}"
            arm_out.mkdir(parents=True, exist_ok=True)
            command = [
                "taskset",
                "-c",
                cpus[card],
                sys.executable,
                str(KIT / "verify_loop.py"),
                "--tree",
                arms[name],
                "--card",
                str(card),
                "--port",
                str(port_of(card, block)),
                "--out",
                str(arm_out),
                "--preset",
                args.preset,
                "--cells",
                args.cells,
                "--serve-extra",
                extras.get(name, ""),
                *(["--probe"] if args.probe else []),
                *(["--events"] if args.events else []),
            ]
            with open(out / "pair.log", "a", encoding="utf-8") as log:
                log.write(
                    f"{time.strftime('%H:%M:%S')} block {block} card {card} {shlex.join(command)}\n"
                )
            with open(arm_out / "loop.log", "w", encoding="utf-8") as loop_log:
                processes.append(
                    (
                        name,
                        subprocess.Popen(
                            command, stdout=loop_log, stderr=subprocess.STDOUT
                        ),
                    )
                )
        for name, process in processes:
            process.wait()
            with open(out / "pair.log", "a", encoding="utf-8") as log:
                log.write(
                    f"{time.strftime('%H:%M:%S')} block {block} {name} exit {process.returncode}\n"
                )
    with open(out / "report.txt", "w", encoding="utf-8") as report:
        subprocess.run(
            [
                sys.executable,
                str(KIT / "verify_report.py"),
                str(out),
                "--arms",
                ",".join(names),
                "--blocks",
                str(args.blocks),
            ],
            stdout=report,
            stderr=subprocess.STDOUT,
            check=False,
        )


if __name__ == "__main__":
    main()
