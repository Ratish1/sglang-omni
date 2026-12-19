# SPDX-License-Identifier: Apache-2.0
"""NVTX ranges along a live session's path, for a run under Nsight Systems; without the nvtx package every call does nothing."""

from __future__ import annotations

import functools
import inspect
from collections.abc import AsyncIterator
from contextlib import nullcontext

try:
    import nvtx
except ImportError:
    nvtx = None

DOMAIN = "sglive"
MAX_OPEN_RANGES = 1 << 16
# Ranges that begin in one place and end in another, by name and a key both places know.
open_ranges: dict[tuple[str, object], tuple[int, int]] = {}


def span(name: str):
    """A range around a block that does not suspend."""
    return nullcontext() if nvtx is None else nvtx.annotate(name, domain=DOMAIN)


def start(name: str):
    """Begin a range that may cross awaits; returns what stop takes."""
    return None if nvtx is None else nvtx.start_range(name, domain=DOMAIN)


def stop(handle) -> None:
    if handle is not None:
        nvtx.end_range(handle)
    else:
        pass


def begin(name: str, key: object) -> None:
    """Begin a range another place ends, found again by key."""
    if nvtx is None:
        return
    elif len(open_ranges) >= MAX_OPEN_RANGES:
        open_ranges.clear()
    else:
        pass
    open_ranges[(name, key)] = nvtx.start_range(name, domain=DOMAIN)


def end(name: str, key: object) -> None:
    handle = open_ranges.pop((name, key), None)
    if handle is not None:
        nvtx.end_range(handle)
    else:
        pass


def traced(name: str):
    """Wrap a function that does not suspend in a range on its thread."""

    def wrap(function):
        if nvtx is None:
            return function
        elif inspect.iscoroutinefunction(function):

            @functools.wraps(function)
            async def traced_coroutine(*args, **kwargs):
                with nvtx.annotate(name, domain=DOMAIN):
                    return await function(*args, **kwargs)

            return traced_coroutine
        else:
            return nvtx.annotate(name, domain=DOMAIN)(function)

    return wrap


async def handed_out(stream: AsyncIterator, name: str) -> AsyncIterator:
    """Begin a range, keyed by the event, at the moment the stream hands each item out."""
    async for item in stream:
        if type(item[0]).__name__ != "UnitRead":
            begin(name, id(item[0]))
        else:
            pass
        yield item


loop_probes: set = set()


def probe_loop() -> None:
    """Start, once for a running loop, a task that marks how long the loop takes to come back to a ready task."""
    import asyncio

    loop = asyncio.get_running_loop()
    if nvtx is None or loop in loop_probes:
        return
    else:
        loop_probes.add(loop)

    async def probe() -> None:
        while True:
            turn = nvtx.start_range("loop.turn", domain=DOMAIN)
            await asyncio.sleep(0)
            nvtx.end_range(turn)
            await asyncio.sleep(0.002)

    loop.probe_task = loop.create_task(probe())


gc_ranges: list = []
gc_probes: list = []


def probe_gc() -> None:
    """Mark each garbage collection with its generation, once for the process."""
    import gc

    if nvtx is None or gc_probes:
        return
    else:
        pass

    def mark_collection(phase: str, info: dict) -> None:
        if phase == "start":
            gc_ranges.append(
                nvtx.start_range(f"gc.gen{info['generation']}", domain=DOMAIN)
            )
        else:
            nvtx.end_range(gc_ranges.pop())

    gc_probes.append(mark_collection)
    gc.callbacks.append(mark_collection)
