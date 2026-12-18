# SPDX-License-Identifier: Apache-2.0
"""What one node of a Session has not taken yet, and the turns interrupted at it."""

from __future__ import annotations

import asyncio
from collections import Counter, deque
from dataclasses import dataclass, field

from sglang_omni.proto.session import TimedChunk


@dataclass(kw_only=True)
class Node:
    """What one node of a graph has not taken yet: (source, chunk, client seq) in arrival order, the chunks each source's edge holds, and wake, set whenever either changes."""

    queued: deque[tuple[str, TimedChunk, int | None]] = field(default_factory=deque)
    counts: Counter[str] = field(default_factory=Counter)
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    # note (Junnan Li): Interrupted reply IDs remain fenced until the graph closes; late tools may outlive later replies.
    interrupted_turns: set[int] = field(default_factory=set)
    client_sequences: dict[int, int] = field(default_factory=dict)
