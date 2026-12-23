# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any
from unittest.mock import AsyncMock

import pytest

from sglang_omni.audio.vad import Emit, VADEvent
from sglang_omni.client.types import CompletionStreamChunk
from sglang_omni.serve.realtime import completion_turns
from sglang_omni.serve.realtime.completion_turns import CompletionTurnAdapter
from sglang_omni.serve.realtime.output import (
    AudioFinished,
    ResponseFinished,
    TextFinished,
)
from tests.unit_test.fixtures.realtime_fakes import read_at_once


class FakeVAD:
    def __init__(self, config: object | None = None) -> None: ...

    def reset(self) -> None: ...


class Recorder:
    """The adapter's closing events under their wire names."""

    def __init__(self, adapter: CompletionTurnAdapter) -> None:
        self.adapter = adapter

    @property
    def events(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for event, _ in self.adapter.output_sink.outputs:
            if isinstance(event, TextFinished):
                events.append({"type": "response.output_text.done"})
            elif isinstance(event, AudioFinished):
                events.append({"type": "response.output_audio.done"})
            elif isinstance(event, ResponseFinished):
                events.append(
                    {
                        "type": "response.done",
                        "response": {
                            "status": event.status,
                            "status_details": {"reason": event.reason},
                            "output": [{"id": event.item_id}],
                        },
                    }
                )
            else:
                pass
        return events


StreamFactory = Callable[[], AsyncIterator[CompletionStreamChunk]]


class ScriptedClient:
    def __init__(self, streams: list[StreamFactory]) -> None:
        self.streams = list(streams)
        self.requests: list[str] = []
        self.aborted: list[str] = []
        self.abort_hook: Callable[[], Any] | None = None

    async def completion_stream(
        self, request: Any, *, request_id: str, audio_format: str = "wav"
    ) -> AsyncIterator[CompletionStreamChunk]:
        del audio_format
        self.requests.append(request_id)
        async for chunk in self.streams.pop(0)():
            yield chunk

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)
        if self.abort_hook is not None:
            await self.abort_hook()


def make_chunk(
    *, text: str = "", modality: str = "text", finish_reason: str | None = None
) -> CompletionStreamChunk:
    return CompletionStreamChunk(
        request_id="request",
        modality=modality,
        text=text,
        audio_b64="AQI=" if modality == "audio" else None,
        finish_reason=finish_reason,
    )


def make_adapter(
    monkeypatch: pytest.MonkeyPatch, streams: list[StreamFactory]
) -> tuple[CompletionTurnAdapter, Recorder, ScriptedClient]:
    monkeypatch.setattr(completion_turns, "StreamingVAD", FakeVAD)
    client = ScriptedClient(streams)
    adapter = CompletionTurnAdapter(
        client,  # type: ignore[arg-type]
        model_name="qwen3-omni",
        smart_turn_model=None,
    )
    read_at_once(adapter)
    adapter.output_modalities = ("text", "audio")
    return adapter, Recorder(adapter), client


@pytest.mark.asyncio
async def test_abort_finishes_before_transcription_and_omits_cancelled_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response_started = asyncio.Event()
    abort_started = asyncio.Event()
    allow_abort = asyncio.Event()
    abort_done = asyncio.Event()
    transcription_started = asyncio.Event()

    async def response() -> AsyncIterator[CompletionStreamChunk]:
        response_started.set()
        yield make_chunk(text="partial")
        yield make_chunk(modality="audio")
        await abort_done.wait()
        raise RuntimeError("aborted stream")

    async def transcription() -> AsyncIterator[CompletionStreamChunk]:
        assert abort_done.is_set()
        transcription_started.set()
        yield make_chunk(text="original question")
        yield make_chunk(finish_reason="stop")

    adapter, recorder, client = make_adapter(monkeypatch, [response, transcription])

    async def abort() -> None:
        abort_started.set()
        await allow_abort.wait()
        abort_done.set()

    client.abort_hook = abort
    turn = asyncio.create_task(adapter.run_turn("item-user", "audio"))
    await response_started.wait()
    cancel = asyncio.create_task(
        adapter.handle_vad_emit(Emit(VADEvent.SPEECH_STARTED, 0))
    )
    await abort_started.wait()
    await asyncio.sleep(0)
    dispatch_returned_before_abort = cancel.done()
    assert not transcription_started.is_set()
    allow_abort.set()
    await cancel
    await turn

    assert dispatch_returned_before_abort
    assert [item.text for item in adapter.conversation] == ["original question"]
    types = [event["type"] for event in recorder.events]
    assert types.count("response.output_text.done") == 1
    assert types.count("response.output_audio.done") == 1
    assert types.count("response.done") == 1
    response = next(
        e["response"] for e in recorder.events if e["type"] == "response.done"
    )
    assert response["status_details"]["reason"] == "interrupted"


@pytest.mark.asyncio
async def test_failed_abort_cancels_local_response_before_transcription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response_started = asyncio.Event()
    release_response = asyncio.Event()
    transcription_started = asyncio.Event()

    async def response() -> AsyncIterator[CompletionStreamChunk]:
        response_started.set()
        yield make_chunk(text="partial")
        yield make_chunk(modality="audio")
        await release_response.wait()
        yield make_chunk(finish_reason="stop")

    async def transcription() -> AsyncIterator[CompletionStreamChunk]:
        transcription_started.set()
        yield make_chunk(text="original question")
        yield make_chunk(finish_reason="stop")

    adapter, recorder, client = make_adapter(monkeypatch, [response, transcription])

    async def abort() -> None:
        raise RuntimeError("abort failed")

    client.abort_hook = abort
    turn = asyncio.create_task(adapter.run_turn("item-user", "audio"))
    await response_started.wait()
    await adapter.cancel()

    try:
        await asyncio.wait_for(transcription_started.wait(), 0.05)
        transcription_started_before_stream_end = True
    except TimeoutError:
        transcription_started_before_stream_end = False
    terminal_count_before_stream_end = sum(
        event["type"] == "response.done" for event in recorder.events
    )

    release_response.set()
    await turn

    assert transcription_started_before_stream_end
    assert terminal_count_before_stream_end == 1
    response_done = next(
        event["response"]
        for event in recorder.events
        if event["type"] == "response.done"
    )
    assert response_done["status_details"]["reason"] == "client_cancelled"


@pytest.mark.asyncio
async def test_response_cancel_during_transcription_is_a_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcription_started = asyncio.Event()
    release_transcription = asyncio.Event()

    async def response() -> AsyncIterator[CompletionStreamChunk]:
        yield make_chunk(text="answer")
        yield make_chunk(finish_reason="stop")
        yield make_chunk(modality="audio")
        yield make_chunk(modality="audio", finish_reason="stop")

    async def transcription() -> AsyncIterator[CompletionStreamChunk]:
        transcription_started.set()
        await release_transcription.wait()
        yield make_chunk(text="question")
        yield make_chunk(finish_reason="stop")

    adapter, _, client = make_adapter(monkeypatch, [response, transcription])
    turn = asyncio.create_task(adapter.run_turn("item-user", "audio"))
    await transcription_started.wait()

    await adapter.cancel()

    assert client.aborted == []
    release_transcription.set()
    await turn


@pytest.mark.asyncio
async def test_speech_blocks_queued_response_until_speech_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _, _ = make_adapter(monkeypatch, [])
    response_started = asyncio.Event()

    async def run_turn(_item_id: str, _audio: str) -> None:
        response_started.set()

    adapter.run_turn = AsyncMock(side_effect=run_turn)  # type: ignore[method-assign]
    await adapter.handle_vad_emit(Emit(VADEvent.SPEECH_STARTED, 0))
    await adapter.response_queue.put(("queued", "audio"))
    adapter.queue_drainer = asyncio.create_task(adapter.drain_queue())
    await asyncio.sleep(0)
    adapter.run_turn.assert_not_awaited()

    await adapter.handle_vad_emit(Emit(VADEvent.SPEECH_STOPPED, 0))
    await asyncio.wait_for(response_started.wait(), 1)
    adapter.run_turn.assert_awaited_once_with("queued", "audio")
    await adapter.close()


@pytest.mark.asyncio
async def test_pending_response_is_cancelled_before_stream_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, recorder, client = make_adapter(monkeypatch, [])
    adapter.response_start_pending = True
    await adapter.handle_vad_emit(Emit(VADEvent.SPEECH_STARTED, 0))

    assert (await adapter.run_response("audio")).text == ""
    assert client.requests == []
    response = next(
        e["response"] for e in recorder.events if e["type"] == "response.done"
    )
    assert response["status_details"]["reason"] == "interrupted"


@pytest.mark.asyncio
async def test_teardown_cancels_turn_without_starting_transcription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response_started = asyncio.Event()

    async def response() -> AsyncIterator[CompletionStreamChunk]:
        response_started.set()
        await asyncio.Event().wait()
        yield make_chunk()

    adapter, _, client = make_adapter(monkeypatch, [response])
    turn = asyncio.create_task(adapter.run_turn("item-user", "audio"))
    adapter.active_task = turn
    await response_started.wait()

    await adapter.close()

    assert turn.cancelled()
    assert len(client.requests) == 1
    assert adapter.conversation == []
