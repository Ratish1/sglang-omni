# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from sglang_omni.audio.vad import Emit, VADEvent
from sglang_omni.client.types import CompletionStreamChunk
from sglang_omni.serve.realtime import completion_turns
from sglang_omni.serve.realtime.types import ProtocolError
from tests.unit_test.serve.test_realtime_barge_in import make_adapter, make_chunk


def make_assistant_item_id(events: list[dict]) -> str:
    response_done = next(event for event in events if event["type"] == "response.done")
    return response_done["response"]["output"][0]["id"]


def response_stream() -> AsyncIterator[CompletionStreamChunk]:
    async def response() -> AsyncIterator[CompletionStreamChunk]:
        yield make_chunk(text="full assistant answer")
        yield make_chunk(finish_reason="stop")
        yield make_chunk(modality="audio")
        yield make_chunk(modality="audio", finish_reason="stop")

    return response()


def test_cancelled_assistant_item_tombstones_are_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _, _ = make_adapter(monkeypatch, [])

    for index in range(65):
        adapter.remember_cancelled_assistant_item(f"assistant-{index}")

    assert list(adapter.cancelled_assistant_item_ids) == [
        f"assistant-{index}" for index in range(1, 65)
    ]


@pytest.mark.asyncio
async def test_truncate_before_history_append_omits_pending_assistant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcription_started = asyncio.Event()
    release_transcription = asyncio.Event()

    async def transcription() -> AsyncIterator[CompletionStreamChunk]:
        transcription_started.set()
        await release_transcription.wait()
        yield make_chunk(text="question")
        yield make_chunk(finish_reason="stop")

    adapter, recorder, _ = make_adapter(monkeypatch, [response_stream, transcription])
    turn = asyncio.create_task(adapter.run_turn("user-item", "audio"))
    await transcription_started.wait()

    await adapter.truncate(make_assistant_item_id(recorder.events), 240)
    release_transcription.set()
    await turn

    assert [(item.role, item.text) for item in adapter.conversation] == [
        ("user", "question")
    ]


@pytest.mark.asyncio
async def test_truncate_after_history_append_removes_recorded_assistant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def transcription() -> AsyncIterator[CompletionStreamChunk]:
        yield make_chunk(text="question")
        yield make_chunk(finish_reason="stop")

    adapter, recorder, _ = make_adapter(monkeypatch, [response_stream, transcription])
    await adapter.run_turn("user-item", "audio")

    await adapter.truncate(make_assistant_item_id(recorder.events), 400)

    assert [(item.role, item.text) for item in adapter.conversation] == [
        ("user", "question")
    ]


@pytest.mark.asyncio
async def test_truncate_after_cancelled_response_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A late truncate is a no-op after cancellation already omitted the item."""
    response_started = asyncio.Event()
    transcription_started = asyncio.Event()
    release_transcription = asyncio.Event()

    async def response() -> AsyncIterator[CompletionStreamChunk]:
        response_started.set()
        yield make_chunk(text="partial assistant answer")
        yield make_chunk(modality="audio")
        await asyncio.Event().wait()

    async def transcription() -> AsyncIterator[CompletionStreamChunk]:
        transcription_started.set()
        await release_transcription.wait()
        yield make_chunk(text="question")
        yield make_chunk(finish_reason="stop")

    adapter, recorder, _ = make_adapter(monkeypatch, [response, transcription])
    turn = asyncio.create_task(adapter.run_turn("user-item", "audio"))
    await response_started.wait()
    await adapter.handle_vad_emit(Emit(VADEvent.SPEECH_STARTED, 0))
    await transcription_started.wait()

    await adapter.truncate(make_assistant_item_id(recorder.events), 10)

    release_transcription.set()
    await turn
    assert [(item.role, item.text) for item in adapter.conversation] == [
        ("user", "question")
    ]


@pytest.mark.asyncio
async def test_unknown_truncate_item_does_not_mutate_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def transcription() -> AsyncIterator[CompletionStreamChunk]:
        yield make_chunk(text="question")
        yield make_chunk(finish_reason="stop")

    adapter, _, _ = make_adapter(monkeypatch, [response_stream, transcription])
    await adapter.run_turn("user-item", "audio")
    history_before = list(adapter.conversation)

    with pytest.raises(ProtocolError) as error:
        await adapter.truncate("missing-item", 10)

    assert error.value.code == "item_not_found"
    assert adapter.conversation == history_before


@pytest.mark.parametrize(("response_token_cap"), [8, None])
def test_transcription_pass_has_its_own_token_cap(
    monkeypatch: pytest.MonkeyPatch,
    response_token_cap: int | None,
) -> None:
    adapter, _, _ = make_adapter(monkeypatch, [])
    adapter.max_new_tokens = response_token_cap

    response_request = adapter.build_response_request("audio")
    transcription_request = adapter.build_transcription_request("audio")

    assert response_request.sampling.max_new_tokens == response_token_cap
    assert (
        transcription_request.sampling.max_new_tokens
        == completion_turns.TRANSCRIPTION_MAX_NEW_TOKENS
    )
