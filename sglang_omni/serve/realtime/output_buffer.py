"""Realtime output delivery and completion state."""

import asyncio
import json
import math
from collections import deque
from dataclasses import dataclass, replace

from sglang_omni.serve.realtime.control import Closed, ControlEvent, Failure
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    FunctionCallFinished,
    InputTranscription,
    OutputEvent,
    PluginChunk,
    ResponseEvent,
    ResponseFinished,
    ResponseProgress,
    ResponseScreen,
    ResponseStarted,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.types import (
    ContextLimitError,
    Envelope,
    OutputBudgetError,
    RuntimeLimits,
    Unit,
)

# Note (Junnan Li): The JSON of one server event around its audio or text: type, event and item ids, indexes.
ENVELOPE_BYTES = 256


def envelope_size_bytes(envelope: Envelope) -> int:
    """The bytes the event puts on the websocket: its base64 audio or UTF-8 text plus the envelope."""
    event = envelope.event
    if isinstance(event, AudioDelta):
        return math.ceil(len(event.pcm) / 3) * 4 + ENVELOPE_BYTES
    elif isinstance(
        event,
        (TextDelta, TextFinished, ResponseFinished, ResponseScreen, InputTranscription),
    ):
        return len(event.text.encode()) + ENVELOPE_BYTES
    elif isinstance(event, FunctionCallFinished):
        return len(event.arguments.encode()) + ENVELOPE_BYTES
    elif isinstance(event, PluginChunk) and isinstance(event.payload, bytes):
        return math.ceil(len(event.payload) / 3) * 4 + ENVELOPE_BYTES
    elif isinstance(event, PluginChunk):
        return len(json.dumps(event.payload).encode()) + ENVELOPE_BYTES
    else:
        return ENVELOPE_BYTES


@dataclass(kw_only=True)
class WireResponse:
    """The latest response as the connection knows it: the modalities it was granted, the length of its text, and whether the client has its response.created and its response.done."""

    response_id: str
    # Note (Junnan Li): Keep each response's negotiated modalities across hot updates.
    output_modalities: tuple[str, ...]
    text_chars: int = 0
    is_created_sent: bool = False
    is_finished_sent: bool = False


class OutputBuffer:
    """What waits for the connection's sender: replies to commands, receipts, closing events, and the events of the one output the sender has taken."""

    def __init__(self, limits: RuntimeLimits) -> None:
        self.limits = limits
        self.queued_envelopes: deque[tuple[Envelope, int]] = deque()
        self.queued_bytes = 0
        self.output_ready = asyncio.Event()
        self.next_chunk_index = 0
        self.response: WireResponse | None = None

    def append_unbounded(self, envelope: Envelope, size_bytes: int) -> None:
        self.queued_envelopes.append((envelope, size_bytes))
        self.queued_bytes += size_bytes
        self.output_ready.set()

    def enqueue(self, envelope: Envelope) -> None:
        size_bytes = envelope_size_bytes(envelope)
        if self.queued_bytes + size_bytes > self.limits.max_output_bytes:
            raise OutputBudgetError()
        else:
            pass
        self.append_unbounded(envelope, size_bytes)

    def dequeue(self) -> Envelope | None:
        if not self.queued_envelopes:
            return None
        else:
            envelope, size_bytes = self.queued_envelopes.popleft()
            self.queued_bytes -= size_bytes
            return envelope

    def clear(self) -> None:
        self.queued_envelopes.clear()
        self.queued_bytes = 0

    def emit(
        self,
        event: OutputEvent,
        unit: Unit | None,
        output_modalities: tuple[str, ...],
    ) -> None:
        if isinstance(event, ResponseStarted):
            self.response = WireResponse(
                response_id=event.response_id, output_modalities=output_modalities
            )
        else:
            pass
        response = self.response
        if (
            response is not None
            and isinstance(event, ResponseEvent)
            and event.response_id == response.response_id
        ):
            modalities = response.output_modalities
        else:
            modalities = output_modalities
        if (
            isinstance(event, (AudioDelta, ResponseProgress, AudioFinished))
            and "audio" not in modalities
        ):
            return
        elif isinstance(event, ResponseFinished) and "audio" not in modalities:
            event = replace(event, has_audio=False)
        else:
            pass
        if response is not None and isinstance(event, (TextDelta, TextFinished)):
            if isinstance(event, TextDelta):
                response.text_chars += len(event.text)
            else:
                response.text_chars = len(event.text)
            if response.text_chars > self.limits.max_history_chars:
                raise ContextLimitError()
            else:
                pass
        else:
            pass
        self.enqueue(
            Envelope(
                event=event,
                unit=unit,
                chunk_index=self.next_chunk_index,
                output_modalities=tuple(modalities),
            )
        )
        self.next_chunk_index += 1

    def ends_sent_response(self, event: OutputEvent | ControlEvent) -> bool:
        """Whether the event closes a response the client has the start of and not yet the end."""
        response = self.response
        return (
            response is not None
            and response.is_created_sent
            and not response.is_finished_sent
            and isinstance(event, (TextFinished, AudioFinished, ResponseFinished))
            and event.response_id == response.response_id
        )

    def finish_response(self, closing_events: list[OutputEvent]) -> None:
        """Queue the events that close the adapter's open response, when the client has its start."""
        response = self.response
        for event in closing_events:
            if not self.ends_sent_response(event):
                continue
            elif isinstance(event, AudioFinished) and (
                "audio" not in response.output_modalities
            ):
                continue
            elif isinstance(event, ResponseFinished) and (
                "audio" not in response.output_modalities
            ):
                event = replace(event, has_audio=False)
            else:
                pass
            envelope = Envelope(
                event=event,
                is_control=True,
                output_modalities=tuple(response.output_modalities),
            )
            self.append_unbounded(envelope, envelope_size_bytes(envelope))

    def before_send(self, envelope: Envelope) -> None:
        """Close must observe what the client has before the socket send yields."""
        event, response = envelope.event, self.response
        if response is None or not isinstance(event, ResponseEvent):
            pass
        elif event.response_id != response.response_id:
            pass
        elif isinstance(event, ResponseStarted):
            response.is_created_sent = True
        elif isinstance(event, ResponseFinished):
            response.is_finished_sent = True
        else:
            pass

    def enqueue_terminal(self, event: Failure | Closed) -> None:
        # Note (Junnan Li): Terminal notifications must remain deliverable after media overflow; so must the end of a response the client has the start of.
        self.queued_envelopes = deque(
            (envelope, size_bytes)
            for envelope, size_bytes in self.queued_envelopes
            if isinstance(envelope.event, Failure)
            or self.ends_sent_response(envelope.event)
        )
        self.queued_bytes = sum(size_bytes for _, size_bytes in self.queued_envelopes)
        envelope = Envelope(event=event, is_control=True)
        self.append_unbounded(envelope, envelope_size_bytes(envelope))
