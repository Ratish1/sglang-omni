"""The paths a Qwen3-Omni video request can take besides a clean answer, against one running server.

usage: python3 failure_paths.py --port 25000 --out <dir>

  forms       the shortest Video-MME CI video one request at a time as a local path, a file:// URL and a base64 data
              URL, each sent twice; one request in flight runs the same kernels on any tree, so the texts are compared
              across forms and against the other arm
  dropped     32 Video-MME CI requests at 16 in flight, each closed by the client after a seeded delay of 0.2 to 3 s,
              so requests end while waiting for a video thread, loading, resizing, encoding and prefilling
  unloadable  8 requests naming a missing file and 8 naming a file of random bytes; each must come back as an error
  after       the 50 Video-MME CI videos at 8 in flight; every one must succeed, and the report reads their latency
              against the same requests on a server that took no failures

Writes result.json: per phase what came back (status codes, errors, texts) and each request's latency.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import random
import time
from pathlib import Path

import httpx

from benchmarks.dataset.videomme import load_videomme_samples

HOST = "127.0.0.1"
REPO_ID = "zhaochenyang20/Video_MME_ci"
VIDEO_SETTINGS = {
    "video_fps": 2,
    "video_max_frames": 128,
    "video_max_pixels": 401408,
}
REQUEST_TIMEOUT_S = 500.0
DROP_SEED = 1129
DROPPED = 32
DROPPED_IN_FLIGHT = 16
DROP_DELAY_S = (0.2, 3.0)
UNLOADABLE_EACH = 8
AFTER_IN_FLIGHT = 8
FORM_REPEATS = 2
RANDOM_VIDEO_BYTES = 1 << 20
ERROR_TEXT_CHARS = 300


def payload(prompt: str, video: str) -> dict[str, object]:
    """The body the Video-MME benchmark sends for one sample (benchmarks/tasks/video_understanding.py)."""
    return {
        "model": "qwen3-omni",
        "messages": [{"role": "user", "content": prompt}],
        "videos": [video],
        "modalities": ["text"],
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": False,
        **VIDEO_SETTINGS,
    }


async def send(
    client: httpx.AsyncClient,
    body: dict[str, object],
    *,
    drop_after_s: float | None = None,
) -> dict[str, object]:
    """One request's outcome: its status, text or error, and its latency; a dropped one records when it was closed."""
    started = time.perf_counter()
    request = client.post("/v1/chat/completions", json=body, timeout=REQUEST_TIMEOUT_S)
    try:
        if drop_after_s is None:
            response = await request
        else:
            response = await asyncio.wait_for(request, timeout=drop_after_s)
    except asyncio.TimeoutError:
        return {
            "dropped_after_s": drop_after_s,
            "latency_s": time.perf_counter() - started,
        }
    except httpx.HTTPError as exc:
        return {
            "error": f"{type(exc).__name__}: {exc}"[:ERROR_TEXT_CHARS],
            "latency_s": time.perf_counter() - started,
        }
    outcome: dict[str, object] = {
        "status": response.status_code,
        "latency_s": time.perf_counter() - started,
    }
    if response.status_code == 200:
        outcome["text"] = response.json()["choices"][0]["message"]["content"]
    else:
        outcome["error"] = response.text[:ERROR_TEXT_CHARS]
    return outcome


async def bounded(
    client: httpx.AsyncClient,
    bodies: list[dict[str, object]],
    in_flight: int,
    drops: list[float | None] | None = None,
) -> list[dict[str, object]]:
    slots = asyncio.Semaphore(in_flight)

    async def one(index: int) -> dict[str, object]:
        async with slots:
            return await send(
                client,
                bodies[index],
                drop_after_s=None if drops is None else drops[index],
            )

    return list(await asyncio.gather(*(one(index) for index in range(len(bodies)))))


async def run(port: int, out: Path) -> dict[str, object]:
    samples = load_videomme_samples(repo_id=REPO_ID)
    shortest = min(samples, key=lambda sample: os.path.getsize(sample.video_path))
    video_bytes = Path(shortest.video_path).read_bytes()
    forms = {
        "path": shortest.video_path,
        "file_url": Path(shortest.video_path).resolve().as_uri(),
        "data_url": f"data:video/mp4;base64,{base64.b64encode(video_bytes).decode()}",
    }
    random_video = out / "random_bytes.mp4"
    random_video.write_bytes(random.Random(DROP_SEED).randbytes(RANDOM_VIDEO_BYTES))
    drop_draws = random.Random(DROP_SEED)
    result: dict[str, object] = {"shortest_video": shortest.video_path}
    async with httpx.AsyncClient(
        base_url=f"http://{HOST}:{port}",
        trust_env=False,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=0),
    ) as client:
        result["forms"] = {
            form: [
                await send(client, payload(shortest.prompt, video))
                for _ in range(FORM_REPEATS)
            ]
            for form, video in forms.items()
        }
        dropped_samples = [samples[index % len(samples)] for index in range(DROPPED)]
        result["dropped"] = await bounded(
            client,
            [payload(sample.prompt, sample.video_path) for sample in dropped_samples],
            DROPPED_IN_FLIGHT,
            drops=[drop_draws.uniform(*DROP_DELAY_S) for _ in dropped_samples],
        )
        result["unloadable"] = await bounded(
            client,
            [payload(shortest.prompt, str(out / "missing.mp4"))] * UNLOADABLE_EACH
            + [payload(shortest.prompt, str(random_video))] * UNLOADABLE_EACH,
            UNLOADABLE_EACH,
        )
        health = await client.get("/health", timeout=30)
        result["health_after_failures"] = health.status_code
        started = time.perf_counter()
        result["after"] = await bounded(
            client,
            [payload(sample.prompt, sample.video_path) for sample in samples],
            AFTER_IN_FLIGHT,
        )
        result["after_wall_s"] = time.perf_counter() - started
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = asyncio.run(run(args.port, out))
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    after = result["after"]
    print(
        f"forms {[[outcome.get('status') for outcome in outcomes] for outcomes in result['forms'].values()]}, "
        f"unloadable statuses {[outcome.get('status') for outcome in result['unloadable']]}, health "
        f"{result['health_after_failures']}, after {sum(outcome.get('status') == 200 for outcome in after)} of "
        f"{len(after)} answered in {result['after_wall_s']:.1f} s"
    )


if __name__ == "__main__":
    main()
