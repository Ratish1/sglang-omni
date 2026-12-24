# SPDX-License-Identifier: Apache-2.0
"""What the client sent and the session has not taken yet, in one order."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass

from sglang_omni.serve.realtime.types import ProtocolError

# note (cuzmi): The task runner of MiniCPM-o's checkpoint hands the model no longer result than this.
MAX_CALL_OUTPUT_CHARACTERS = 3000


@dataclass(kw_only=True)
class CallAnswer:
    """The client's result of a function call; completion says whether the session took it."""

    call_id: str
    output: str
    completion: asyncio.Future[None]

    def finish(self, error: Exception | None = None) -> None:
        if self.completion.cancelled():
            return
        elif error is not None:
            self.completion.set_exception(error)
        else:
            self.completion.set_result(None)


def check_call_output(output: str) -> None:
    """Refuse a result no model can take."""
    if not output.strip():
        raise ProtocolError(
            "invalid_request", "function call output is blank", "item.output"
        )
    elif len(output) > MAX_CALL_OUTPUT_CHARACTERS:
        raise ProtocolError(
            "invalid_request",
            f"function call output exceeds {MAX_CALL_OUTPUT_CHARACTERS} characters",
            "item.output",
        )
    else:
        pass


class Commit:
    """The client ends its turn here."""


InputItem = bytearray | Commit | CallAnswer


class InputQueue:
    """Spans of audio, and the commits and answers between them."""

    def __init__(self) -> None:
        self.items: deque[InputItem] = deque()

    @property
    def audio_bytes(self) -> int:
        return sum(len(item) for item in self.items if isinstance(item, bytearray))

    @property
    def answers(self) -> list[CallAnswer]:
        return [item for item in self.items if isinstance(item, CallAnswer)]

    def append_audio(self, pcm: bytes) -> None:
        if self.items and isinstance(self.items[-1], bytearray):
            self.items[-1].extend(pcm)
        else:
            self.items.append(bytearray(pcm))

    def append_commit(self) -> None:
        self.items.append(Commit())

    def audio_by_turn(self) -> list[int]:
        """The bytes of audio before each commit, then those behind the last."""
        byte_counts = [0]
        for item in self.items:
            if isinstance(item, bytearray):
                byte_counts[-1] += len(item)
            elif isinstance(item, Commit):
                byte_counts.append(0)
            else:
                pass
        return byte_counts

    def append_answer(self, answer: CallAnswer, unit_bytes: int) -> None:
        """Queue an answer behind the whole units; a unit still filling up is not split, so the answer goes before it."""
        filling = self.audio_bytes % unit_bytes
        if filling:
            span = self.items.pop()
            whole, partial = span[:-filling], span[-filling:]
            self.items.extend(item for item in (whole, answer, partial) if item)
        else:
            self.items.append(answer)

    def front(self) -> InputItem | None:
        """The next item; an answer whose sender has gone is passed over."""
        while self.items and (
            isinstance(self.items[0], CallAnswer)
            and self.items[0].completion.cancelled()
        ):
            self.items.popleft()
        return self.items[0] if self.items else None

    def pop(self) -> InputItem:
        return self.items.popleft()

    def take_audio(self, byte_count: int) -> bytes:
        """The audio at the front, at most byte_count of it and none past a commit or an answer."""
        if not self.items or not isinstance(self.items[0], bytearray):
            return b""
        else:
            span = self.items[0]
        pcm = bytes(span[:byte_count])
        del span[:byte_count]
        if span:
            pass
        else:
            self.items.popleft()
        return pcm

    def drop_audio(self) -> None:
        self.items = deque(
            item for item in self.items if not isinstance(item, bytearray)
        )
