# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
from starlette.websockets import WebSocketState

from sglang_omni.audio.vad import Emit, VADEvent
from sglang_omni.client.types import CompletionStreamChunk
from sglang_omni.serve.realtime import completion_turns
from sglang_omni.serve.realtime import session as session_module
from sglang_omni.serve.realtime.completion_turns import CompletionTurnAdapter
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    InputTranscription,
    ResponseFinished,
    ResponseStarted,
    SpeechStarted,
    SpeechStopped,
    TextDelta,
    TextFinished,
    UnitRead,
)
from sglang_omni.serve.realtime.session import RealtimeSession
from sglang_omni.serve.realtime.types import ProtocolError, Unit

StreamFactory = Callable[[], AsyncIterator[CompletionStreamChunk]]
PCM = bytes(range(256)) * 8


class ScriptedVAD:
    script: list[list[Emit]] = []

    def __init__(self, config: object | None = None) -> None:
        self.calls = 0

    def process(self, pcm_bytes: bytes) -> list[Emit]:
        emits = (
            ScriptedVAD.script[self.calls]
            if self.calls < len(ScriptedVAD.script)
            else []
        )
        self.calls += 1
        return emits

    def reset(self) -> None:
        pass


class RecordingWebSocket:
    application_state = WebSocketState.CONNECTED
    client_state = WebSocketState.CONNECTED

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def send_text(self, payload: str) -> None:
        self.events.append(json.loads(payload))

    async def close(self) -> None:
        self.application_state = WebSocketState.DISCONNECTED


class RecordingClient:
    def __init__(self, streams: list[StreamFactory]) -> None:
        self.streams = list(streams)
        self.requests: list[tuple[Any, str]] = []
        self.aborted = 0

    async def completion_stream(
        self, request: Any, *, request_id: str, audio_format: str = "wav"
    ) -> AsyncIterator[CompletionStreamChunk]:
        self.requests.append((request, audio_format))
        async for chunk in self.streams.pop(0)():
            yield chunk

    async def abort(self, request_id: str) -> None:
        self.aborted += 1


def chunk(
    *, text: str = "", modality: str = "text", finish_reason: str | None = None
) -> CompletionStreamChunk:
    return CompletionStreamChunk(
        request_id="request",
        modality=modality,
        text=text,
        audio_b64=(
            base64.b64encode(b"\x01\x02\x03\x04").decode()
            if modality == "audio"
            else None
        ),
        finish_reason=finish_reason,
    )


def legacy_trace(events: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    trace: list[tuple[Any, ...]] = []
    for event in events:
        kind = event["type"]
        if kind == "input_audio_buffer.speech_started":
            trace.append(("speech_started", event["audio_start_ms"]))
        elif kind == "input_audio_buffer.speech_stopped":
            trace.append(("speech_stopped", event["audio_end_ms"]))
        elif kind == "response.created":
            trace.append(("response_started",))
        elif kind == "response.text.delta":
            trace.append(("text_delta", event["delta"]))
        elif kind == "response.audio.delta":
            trace.append(("audio_delta", base64.b64decode(event["delta"])))
        elif kind == "response.text.done":
            trace.append(("text_finished", event["text"]))
        elif kind == "response.audio.done":
            trace.append(("audio_finished",))
        elif kind == "response.done":
            response = event["response"]
            content = response["output"][0]["content"]
            trace.append(
                (
                    "response_finished",
                    response["status"],
                    response["status_details"]["reason"],
                    content[0]["text"],
                    len(content) == 2,
                )
            )
        elif kind == "conversation.item.input_audio_transcription.delta":
            trace.append(("transcript", event["delta"], False))
        elif kind == "conversation.item.input_audio_transcription.completed":
            trace.append(("transcript", event["transcript"], True))
        else:
            pass
    return trace


def adapter_trace(adapter: CompletionTurnAdapter) -> list[tuple[Any, ...]]:
    trace: list[tuple[Any, ...]] = []
    for event, _ in adapter.queue.items:
        if isinstance(event, SpeechStarted):
            trace.append(("speech_started", event.audio_start_ms))
        elif isinstance(event, SpeechStopped):
            trace.append(("speech_stopped", event.audio_end_ms))
        elif isinstance(event, ResponseStarted):
            trace.append(("response_started",))
        elif isinstance(event, TextDelta):
            trace.append(("text_delta", event.text))
        elif isinstance(event, AudioDelta):
            trace.append(("audio_delta", event.pcm))
        elif isinstance(event, TextFinished):
            trace.append(("text_finished", event.text))
        elif isinstance(event, AudioFinished):
            trace.append(("audio_finished",))
        elif isinstance(event, ResponseFinished):
            trace.append(
                (
                    "response_finished",
                    event.status,
                    event.reason,
                    event.text,
                    event.has_audio,
                )
            )
        elif isinstance(event, InputTranscription):
            trace.append(("transcript", event.text, event.is_final))
        else:
            assert isinstance(event, UnitRead)
    return trace


def request_record(record: tuple[Any, str]) -> tuple[Any, ...]:
    request, audio_format = record
    return (
        request.model,
        [(message.role, message.content) for message in request.messages],
        dataclasses.asdict(request.sampling),
        request.stream,
        request.output_modalities,
        request.metadata,
        audio_format,
    )


def history(conversation: list[Any]) -> list[tuple[str, str]]:
    return [(item.role, item.text) for item in conversation]


async def settle(implementation: Any, client: RecordingClient, requests: int) -> None:
    for _ in range(500):
        if (
            len(client.requests) >= requests
            and implementation.active_task is None
            and implementation.response_queue.empty()
        ):
            return
        else:
            await asyncio.sleep(0.002)
    raise AssertionError("turns did not settle")


async def run_both(
    monkeypatch: pytest.MonkeyPatch,
    streams: Callable[[], list[StreamFactory]],
    scenario: Callable[[Any, Callable[[bytes], Any]], Any],
    modalities: tuple[str, ...] = ("text", "audio"),
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    monkeypatch.setattr(session_module, "StreamingVAD", ScriptedVAD)
    monkeypatch.setattr(completion_turns, "StreamingVAD", ScriptedVAD)
    legacy_client = RecordingClient(streams())
    websocket = RecordingWebSocket()
    legacy = RealtimeSession(
        websocket,  # type: ignore[arg-type]
        client=legacy_client,  # type: ignore[arg-type]
        model_name="qwen3-omni",
        supports_audio_output=True,
    )
    legacy.session_object.modalities = list(modalities)

    async def legacy_append(pcm: bytes) -> None:
        await legacy.dispatch(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm).decode(),
            }
        )

    await scenario(legacy, legacy_append)
    legacy_requests = len(legacy_client.requests)
    await legacy.teardown()

    adapter_client = RecordingClient(streams())
    adapter = CompletionTurnAdapter(
        adapter_client,  # type: ignore[arg-type]
        model_name="qwen3-omni",
        smart_turn_model=None,
    )
    await adapter.open("sess", {"output_modalities": list(modalities)}, asyncio.Event())
    sample = 0

    async def adapter_append(pcm: bytes) -> None:
        nonlocal sample
        await adapter.process(Unit(0, sample, pcm, len(pcm) // 2))
        sample += len(pcm) // 2

    await scenario(adapter, adapter_append)
    await adapter.close()
    assert len(adapter_client.requests) == legacy_requests
    return (
        legacy_trace(websocket.events),
        [request_record(record) for record in legacy_client.requests],
        history(legacy.conversation),
    ), (
        adapter_trace(adapter),
        [request_record(record) for record in adapter_client.requests],
        history(adapter.conversation),
    )


def two_turn_streams() -> list[StreamFactory]:
    async def reply_one() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="Hello")
        yield chunk(modality="audio")
        yield chunk(text=" there", finish_reason="stop")
        yield chunk(modality="audio", finish_reason="stop")

    async def transcript_one() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="hi")
        yield chunk(finish_reason="stop")

    async def reply_two() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="Again")
        yield chunk(modality="audio", finish_reason="stop")
        yield chunk(finish_reason="stop")

    async def transcript_two() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="once more")
        yield chunk(finish_reason="stop")

    return [reply_one, transcript_one, reply_two, transcript_two]


@pytest.mark.asyncio
async def test_two_spoken_turns_match_the_legacy_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ScriptedVAD.script = [
        [Emit(VADEvent.SPEECH_STARTED, 256)],
        [Emit(VADEvent.SPEECH_STOPPED, 1536)],
        [Emit(VADEvent.SPEECH_STARTED, 2304)],
        [Emit(VADEvent.SPEECH_STOPPED, 3840)],
    ]

    async def scenario(implementation: Any, append: Callable[[bytes], Any]) -> None:
        client = implementation.client
        await append(PCM)
        await append(PCM)
        await settle(implementation, client, 2)
        await append(PCM)
        await append(PCM)
        await settle(implementation, client, 4)

    legacy, adapter = await run_both(monkeypatch, two_turn_streams, scenario)
    assert adapter == legacy
    assert legacy[2] == [
        ("user", "hi"),
        ("assistant", "Hello there"),
        ("user", "once more"),
        ("assistant", "Again"),
    ]


@pytest.mark.asyncio
async def test_barge_in_and_truncate_match_the_legacy_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ScriptedVAD.script = [
        [Emit(VADEvent.SPEECH_STARTED, 0)],
        [Emit(VADEvent.SPEECH_STOPPED, 1024)],
        [Emit(VADEvent.SPEECH_STARTED, 1100)],
        [Emit(VADEvent.SPEECH_STOPPED, 2048)],
    ]
    streaming = asyncio.Event()
    hold = asyncio.Event()

    def streams() -> list[StreamFactory]:
        streaming.clear()

        async def interrupted_reply() -> AsyncIterator[CompletionStreamChunk]:
            yield chunk(text="Long")
            yield chunk(modality="audio")
            streaming.set()
            await hold.wait()
            yield chunk(text=" answer", finish_reason="stop")

        async def transcript_one() -> AsyncIterator[CompletionStreamChunk]:
            yield chunk(text="first")
            yield chunk(finish_reason="stop")

        async def reply_two() -> AsyncIterator[CompletionStreamChunk]:
            yield chunk(text="Short", finish_reason="stop")
            yield chunk(modality="audio", finish_reason="stop")

        async def transcript_two() -> AsyncIterator[CompletionStreamChunk]:
            yield chunk(text="second")
            yield chunk(finish_reason="stop")

        return [interrupted_reply, transcript_one, reply_two, transcript_two]

    async def scenario(implementation: Any, append: Callable[[bytes], Any]) -> None:
        client = implementation.client
        await append(PCM)
        await append(PCM)
        await streaming.wait()
        await append(PCM)
        await append(PCM)
        await settle(implementation, client, 4)
        assistant = next(
            item for item in implementation.conversation if item.role == "assistant"
        )
        if isinstance(implementation, CompletionTurnAdapter):
            await implementation.truncate(assistant.item_id, 120.0)
        else:
            await implementation.dispatch(
                {
                    "type": "conversation.item.truncate",
                    "item_id": assistant.item_id,
                    "content_index": 0,
                    "audio_end_ms": 120,
                }
            )

    legacy, adapter = await run_both(monkeypatch, streams, scenario)
    assert adapter == legacy
    assert ("response_finished", "cancelled", "turn_detected", "Long", True) in legacy[
        0
    ]
    assert legacy[2] == [("user", "first"), ("user", "second")]


@pytest.mark.asyncio
async def test_failed_and_audio_missing_replies_match_the_legacy_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ScriptedVAD.script = [
        [Emit(VADEvent.SPEECH_STARTED, 0)],
        [Emit(VADEvent.SPEECH_STOPPED, 1024)],
        [Emit(VADEvent.SPEECH_STARTED, 1100)],
        [Emit(VADEvent.SPEECH_STOPPED, 2048)],
    ]

    def streams() -> list[StreamFactory]:
        async def failing_reply() -> AsyncIterator[CompletionStreamChunk]:
            yield chunk(text="Par")
            raise RuntimeError("pipeline failed")

        async def transcript_one() -> AsyncIterator[CompletionStreamChunk]:
            yield chunk(text="first")
            yield chunk(finish_reason="stop")

        async def silent_reply() -> AsyncIterator[CompletionStreamChunk]:
            yield chunk(text="Words only", finish_reason="stop")

        async def transcript_two() -> AsyncIterator[CompletionStreamChunk]:
            yield chunk(text="second")
            yield chunk(finish_reason="stop")

        return [failing_reply, transcript_one, silent_reply, transcript_two]

    async def scenario(implementation: Any, append: Callable[[bytes], Any]) -> None:
        client = implementation.client
        await append(PCM)
        await append(PCM)
        await settle(implementation, client, 2)
        await append(PCM)
        await append(PCM)
        await settle(implementation, client, 4)

    asyncio.get_running_loop().set_exception_handler(lambda loop, context: None)
    legacy, adapter = await run_both(monkeypatch, streams, scenario)
    assert adapter == legacy
    statuses = [entry[1:3] for entry in legacy[0] if entry[0] == "response_finished"]
    assert statuses == [("failed", "error"), ("failed", "audio_output_missing")]


@pytest.mark.asyncio
async def test_text_only_session_matches_the_legacy_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ScriptedVAD.script = [
        [Emit(VADEvent.SPEECH_STARTED, 0)],
        [Emit(VADEvent.SPEECH_STOPPED, 1024)],
    ]

    def streams() -> list[StreamFactory]:
        async def reply() -> AsyncIterator[CompletionStreamChunk]:
            yield chunk(text="Plain")
            yield chunk(text=" text", finish_reason="length")

        async def transcript() -> AsyncIterator[CompletionStreamChunk]:
            yield chunk(text="ask")
            yield chunk(finish_reason="stop")

        return [reply, transcript]

    async def scenario(implementation: Any, append: Callable[[bytes], Any]) -> None:
        await append(PCM)
        await append(PCM)
        await settle(implementation, implementation.client, 2)

    legacy, adapter = await run_both(
        monkeypatch, streams, scenario, modalities=("text",)
    )
    assert adapter == legacy
    assert legacy[1][0][-1] == "wav"


@pytest.mark.asyncio
async def test_unknown_truncate_item_is_refused() -> None:
    adapter = CompletionTurnAdapter(
        RecordingClient([]),  # type: ignore[arg-type]
        model_name="qwen3-omni",
        smart_turn_model=None,
    )
    await adapter.open("sess", {}, asyncio.Event())
    with pytest.raises(ProtocolError) as error:
        await adapter.truncate("item_missing", 0.0)
    assert error.value.code == "item_not_found"
