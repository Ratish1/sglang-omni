# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import base64
import copy
import dataclasses
import hashlib
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from sglang_omni.audio.vad import Emit, VADEvent
from sglang_omni.client.types import CompletionStreamChunk
from sglang_omni.serve.realtime import completion_turns
from sglang_omni.serve.realtime import runtime as runtime_module
from sglang_omni.serve.realtime.completion_turns import (
    CompletionTurnAdapter,
    completion_turn_capabilities,
)
from sglang_omni.serve.realtime.output import (
    AudioCommitted,
    AudioDelta,
    AudioFinished,
    InputTranscription,
    ItemTruncated,
    ResponseFinished,
    ResponseStarted,
    SpeechStarted,
    SpeechStopped,
    TextDelta,
    TextFinished,
    TurnFailure,
)
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.types import ProtocolError, RuntimeLimits, Unit
from tests.unit_test.fixtures.completion_turns_golden import GOLDEN
from tests.unit_test.fixtures.realtime_fakes import FakeClock, read_at_once
from tests.unit_test.serve.test_realtime_duplex_runtime import (
    running_runtime,
    sending_session,
)

StreamFactory = Callable[[], AsyncIterator[CompletionStreamChunk]]
PCM = bytes(range(256)) * 8
GA_TERMINALS = {
    ("cancelled", "turn_detected"): ("cancelled", "interrupted"),
    ("completed", "length"): ("incomplete", "max_output_tokens"),
}


def ga_golden(name: str) -> dict[str, Any]:
    golden = copy.deepcopy(GOLDEN[name])
    for entry in golden["trace"]:
        if entry[0] == "response_finished":
            entry[1:3] = GA_TERMINALS.get(tuple(entry[1:3]), tuple(entry[1:3]))
        else:
            pass
    return golden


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


def adapter_trace(adapter: CompletionTurnAdapter) -> list[tuple[Any, ...]]:
    trace: list[tuple[Any, ...]] = []
    for event, _ in adapter.output_sink.outputs:
        if isinstance(event, SpeechStarted):
            trace.append(("speech_started", event.audio_start_ms))
        elif isinstance(event, SpeechStopped):
            trace.append(("speech_stopped", event.audio_end_ms))
        elif isinstance(event, AudioCommitted):
            trace.append(("committed",))
        elif isinstance(event, ItemTruncated):
            trace.append(("truncated", event.audio_end_ms))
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
        elif isinstance(event, TurnFailure):
            trace.append(("error", event.code))
        else:
            raise AssertionError(event)
    return trace


def request_record(record: tuple[Any, str]) -> list[Any]:
    request, audio_format = record
    return [
        request.model,
        [[message.role, message.content] for message in request.messages],
        dataclasses.asdict(request.sampling),
        request.stream,
        request.output_modalities,
        [
            hashlib.sha1(uri.encode()).hexdigest()[:16]
            for uri in request.metadata["audios"]
        ],
        audio_format,
    ]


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


async def run_adapter(
    monkeypatch: pytest.MonkeyPatch,
    streams: Callable[[], list[StreamFactory]],
    scenario: Callable[[Any, Callable[[bytes], Any]], Any],
    modalities: tuple[str, ...] = ("text", "audio"),
) -> dict[str, Any]:
    monkeypatch.setattr(completion_turns, "StreamingVAD", ScriptedVAD)
    client = RecordingClient(streams())
    adapter = CompletionTurnAdapter(
        client,  # type: ignore[arg-type]
        model_name="qwen3-omni",
        smart_turn_model=None,
    )
    await adapter.open(
        "sess", {"output_modalities": list(modalities)}, read_at_once(adapter)
    )
    sample = 0

    async def append(pcm: bytes) -> None:
        nonlocal sample
        await adapter.process(Unit(0, sample, pcm, len(pcm) // 2))
        sample += len(pcm) // 2

    await scenario(adapter, append)
    await adapter.close()
    return json.loads(
        json.dumps(
            {
                "trace": [
                    [item.hex() if isinstance(item, bytes) else item for item in entry]
                    for entry in adapter_trace(adapter)
                ],
                "requests": [request_record(record) for record in client.requests],
                "history": history(adapter.conversation),
            }
        )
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
async def test_two_spoken_turns_match_the_recorded_connection(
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

    result = await run_adapter(monkeypatch, two_turn_streams, scenario)
    assert result == ga_golden("two_spoken_turns")
    assert result["history"] == [
        ["user", "hi"],
        ["assistant", "Hello there"],
        ["user", "once more"],
        ["assistant", "Again"],
    ]


@pytest.mark.asyncio
async def test_barge_in_and_truncate_match_the_recorded_connection(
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
        await implementation.truncate(assistant.item_id, 120.0)

    result = await run_adapter(monkeypatch, streams, scenario)
    assert result == ga_golden("barge_in_and_truncate")
    assert ["response_finished", "cancelled", "interrupted", "Long", True] in result[
        "trace"
    ]
    assert result["history"] == [["user", "first"], ["user", "second"]]


@pytest.mark.asyncio
async def test_failed_and_audio_missing_replies_match_the_recorded_connection(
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
    result = await run_adapter(monkeypatch, streams, scenario)
    assert result == ga_golden("failed_and_audio_missing")
    statuses = [
        entry[1:3] for entry in result["trace"] if entry[0] == "response_finished"
    ]
    assert statuses == [["failed", "error"], ["failed", "audio_output_missing"]]


@pytest.mark.asyncio
async def test_text_only_session_matches_the_recorded_connection(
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

    result = await run_adapter(monkeypatch, streams, scenario, modalities=("text",))
    assert result == ga_golden("text_only")
    assert result["requests"][0][-1] == "wav"


@pytest.mark.asyncio
async def test_unknown_truncate_item_is_refused() -> None:
    adapter = CompletionTurnAdapter(
        RecordingClient([]),  # type: ignore[arg-type]
        model_name="qwen3-omni",
        smart_turn_model=None,
    )
    await adapter.open("sess", {}, read_at_once(adapter))
    with pytest.raises(ProtocolError) as error:
        await adapter.truncate("item_missing", 0.0)
    assert error.value.code == "item_not_found"


async def open_adapter(
    monkeypatch: pytest.MonkeyPatch, streams: list[StreamFactory]
) -> CompletionTurnAdapter:
    monkeypatch.setattr(completion_turns, "StreamingVAD", ScriptedVAD)
    adapter = CompletionTurnAdapter(
        RecordingClient(streams),  # type: ignore[arg-type]
        model_name="qwen3-omni",
        smart_turn_model=None,
    )
    await adapter.open("sess", {"output_modalities": ["text"]}, read_at_once(adapter))
    return adapter


@pytest.mark.asyncio
async def test_the_last_unit_is_done_after_the_reply_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ScriptedVAD.script = [
        [Emit(VADEvent.SPEECH_STARTED, 0)],
        [Emit(VADEvent.SPEECH_STOPPED, 1024)],
    ]
    streaming = asyncio.Event()
    hold = asyncio.Event()

    async def reply() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="Answer")
        streaming.set()
        await hold.wait()
        yield chunk(finish_reason="stop")

    async def transcript() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="question", finish_reason="stop")

    adapter = await open_adapter(monkeypatch, [reply, transcript])
    await adapter.process(Unit(0, 0, PCM, 1024))
    await adapter.process(Unit(1, 1024, PCM, 1024))
    await asyncio.wait_for(streaming.wait(), 5)
    last = Unit(2, 2048, b"", 0, eos=True)
    ending = asyncio.create_task(adapter.process(last))
    await asyncio.sleep(0.01)
    assert not ending.done()
    hold.set()
    await asyncio.wait_for(ending, 5)
    assert ("response_finished", "completed", "stop", "Answer", False) in adapter_trace(
        adapter
    )
    await adapter.close()


@pytest.mark.asyncio
async def test_an_utterance_open_at_the_input_end_is_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ScriptedVAD.script = [[Emit(VADEvent.SPEECH_STARTED, 0)]]

    async def reply() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="Answer", finish_reason="stop")

    async def transcript() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="question", finish_reason="stop")

    adapter = await open_adapter(monkeypatch, [reply, transcript])
    await adapter.process(Unit(0, 0, PCM, 1024))
    last = Unit(1, 1024, b"", 0, eos=True)
    await adapter.process(last)
    assert adapter_trace(adapter)[:7] == [
        ("speech_started", 0),
        ("speech_stopped", 64),
        ("committed",),
        ("response_started",),
        ("text_delta", "Answer"),
        ("text_finished", "Answer"),
        ("response_finished", "completed", "stop", "Answer", False),
    ]
    await adapter.close()


def completion_runtime(
    streams: list[StreamFactory], *, supports_audio_output: bool
) -> SessionRuntime:
    client = RecordingClient(streams)
    return SessionRuntime(
        "m",
        completion_turn_capabilities(
            supports_audio_output=supports_audio_output, smart_turn_model=None
        ),
        lambda: CompletionTurnAdapter(client, model_name="m", smart_turn_model=None),  # type: ignore[arg-type]
        RuntimeLimits(),
    )


@pytest.mark.asyncio
async def test_a_cancel_stops_a_reply_the_client_is_still_receiving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply was generated whole into a queue without a limit, so a cancel found it finished and a slow client got all its audio."""
    ScriptedVAD.script = [
        [Emit(VADEvent.SPEECH_STARTED, 0), Emit(VADEvent.SPEECH_STOPPED, 1024)]
    ]
    monkeypatch.setattr(completion_turns, "StreamingVAD", ScriptedVAD)
    taken_chunks = 0

    async def reply() -> AsyncIterator[CompletionStreamChunk]:
        nonlocal taken_chunks
        for _ in range(100):
            taken_chunks += 1
            yield chunk(modality="audio")
        yield chunk(finish_reason="stop")

    async def transcript() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="question", finish_reason="stop")

    runtime = completion_runtime([reply, transcript], supports_audio_output=True)
    async with running_runtime(runtime):
        await runtime.update({"output_modalities": ["text", "audio"]}, "open")
        async with sending_session(runtime, {"response.output_audio.delta"}) as (
            transport,
            _,
        ):
            await runtime.append(PCM, 0, None, "append")
            await asyncio.wait_for(transport.send_started.get(), 5)
            await asyncio.sleep(0.01)
            assert taken_chunks == 1
            await runtime.cancel()
            transport.send_releases.put_nowait(None)
            done = await transport.wait_for_event("response.done")
            events = transport.response_events()

    assert done["response"]["status"] == "cancelled"
    assert [event["type"] for event in events] == [
        "response.created",
        "response.output_audio.delta",
        "response.output_text.done",
        "response.output_audio.done",
        "response.done",
    ]


@pytest.mark.asyncio
async def test_a_detector_change_tells_the_client_its_open_utterance_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client that had heard its speech start waited for an end that never came."""
    ScriptedVAD.script = [[Emit(VADEvent.SPEECH_STARTED, 0)]]
    monkeypatch.setattr(completion_turns, "StreamingVAD", ScriptedVAD)
    runtime = completion_runtime([], supports_audio_output=False)

    def threshold(value: float) -> dict[str, Any]:
        turn_detection = {"type": "server_vad", "threshold": value}
        return {"audio": {"input": {"turn_detection": turn_detection}}}

    async with running_runtime(runtime):
        await runtime.update(threshold(0.5), "open")
        async with sending_session(runtime, set()) as (transport, _):
            await runtime.append(PCM, 0, None, "append")
            await transport.wait_for_event("input_audio_buffer.speech_started")
            await runtime.update(threshold(0.7), "louder")
            await runtime.update(threshold(0.8), "louder still")
            await transport.wait_for_event("session.updated", 3)
    kinds = [event["type"] for event in transport.sent_events]
    assert kinds.count("input_audio_buffer.cleared") == 1
    cleared = kinds.index("input_audio_buffer.cleared")
    assert kinds[cleared + 1 :].count("session.updated") == 2
    assert transport.sent_events[cleared]["client_event_id"] == "louder"


@pytest.mark.asyncio
async def test_a_client_hears_which_speech_became_a_turn_and_that_its_truncate_was_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client counted a turn at every stop of the speech, also at one that left no audio to answer, and waited for the answer to its truncate."""
    ScriptedVAD.script = [
        [
            *(Emit(VADEvent.SPEECH_STARTED, 512), Emit(VADEvent.SPEECH_STOPPED, 512)),
            *(Emit(VADEvent.SPEECH_STARTED, 512), Emit(VADEvent.SPEECH_STOPPED, 1024)),
        ]
    ]
    monkeypatch.setattr(completion_turns, "StreamingVAD", ScriptedVAD)

    async def reply() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(modality="audio")
        yield chunk(text="Answer", finish_reason="stop")

    async def transcript() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="question", finish_reason="stop")

    runtime = completion_runtime([reply, transcript], supports_audio_output=True)
    async with running_runtime(runtime):
        await runtime.update({"output_modalities": ["text", "audio"]}, "open")
        async with sending_session(runtime, set()) as (transport, _):
            await runtime.append(PCM, 0, None, "append")
            done = await transport.wait_for_event("response.done")
            item_id = done["response"]["output"][0]["id"]
            await runtime.truncate(item_id, 120.0)
            truncated = await transport.wait_for_event("conversation.item.truncated")
    stopped, committed = (
        [event["item_id"] for event in transport.sent_events if event["type"] == name]
        for name in (
            "input_audio_buffer.speech_stopped",
            "input_audio_buffer.committed",
        )
    )
    assert len(stopped) == 2 and committed == stopped[1:]
    assert (truncated["item_id"], truncated["content_index"]) == (item_id, 0)
    assert truncated["audio_end_ms"] == 120.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fails", "reason", "code"),
    [
        (True, "error", "response_generation_failed"),
        (False, "audio_output_missing", "audio_output_missing"),
    ],
)
async def test_a_failed_reply_tells_the_client_why_and_the_session_goes_on(
    monkeypatch: pytest.MonkeyPatch, fails: bool, reason: str, code: str
) -> None:
    """The client got a failed response and no word of the cause, which the old session had sent as an error."""
    ScriptedVAD.script = [
        [Emit(VADEvent.SPEECH_STARTED, 0), Emit(VADEvent.SPEECH_STOPPED, 1024)]
    ]
    monkeypatch.setattr(completion_turns, "StreamingVAD", ScriptedVAD)

    async def reply() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="Par")
        if fails:
            raise RuntimeError("pipeline failed")
        else:
            yield chunk(finish_reason="stop")

    async def transcript() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="question", finish_reason="stop")

    asyncio.get_running_loop().set_exception_handler(lambda loop, context: None)
    runtime = completion_runtime([reply, transcript], supports_audio_output=True)
    async with running_runtime(runtime):
        await runtime.update({"output_modalities": ["text", "audio"]}, "open")
        async with sending_session(runtime, set()) as (transport, _):
            await runtime.append(PCM, 0, None, "append")
            done = await transport.wait_for_event("response.done")
            error = await transport.wait_for_event("error")
            assert runtime.state == "OPEN"
    assert done["response"]["status_details"]["reason"] == reason
    assert (error["error"]["code"], error["sglang"]) == (code, {"fatal": False})
    kinds = [event["type"] for event in transport.sent_events]
    assert kinds.index("error") < kinds.index("response.done")


@pytest.mark.asyncio
async def test_a_client_that_asks_for_manual_turns_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session echoed no detector while its detector went on ending turns, and the next partial update put the default detector in its place."""
    monkeypatch.setattr(completion_turns, "StreamingVAD", ScriptedVAD)
    runtime = completion_runtime([], supports_audio_output=False)
    async with running_runtime(runtime):
        await runtime.update({}, "open")
        with pytest.raises(ProtocolError) as error:
            await runtime.update(
                {"audio": {"input": {"turn_detection": None}}}, "manual"
            )
        assert "turn_detection" not in runtime.config["audio"]["input"]
    assert error.value.code == "not_applicable"


@pytest.mark.asyncio
async def test_a_waiting_update_changes_no_setting_before_it_is_granted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queued reply that started while an update waited for the detector made audio the connection had not been granted, which it then dropped."""
    adapter = await open_adapter(monkeypatch, [])
    async with adapter.input_lock:
        updating = asyncio.create_task(
            adapter.update({"output_modalities": ["text", "audio"]}, 0)
        )
        await asyncio.sleep(0.01)
        assert adapter.output_modalities == ("text",)
    await updating
    assert adapter.output_modalities == ("text", "audio")
    await adapter.close()


@pytest.mark.asyncio
async def test_a_reply_past_the_text_limit_closes_the_session_under_its_own_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The error of a reply the connection could not take was lost with the turn, so the client waited for an end that never came."""
    ScriptedVAD.script = [
        [Emit(VADEvent.SPEECH_STARTED, 0), Emit(VADEvent.SPEECH_STOPPED, 1024)]
    ]
    monkeypatch.setattr(completion_turns, "StreamingVAD", ScriptedVAD)

    async def reply() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="x" * (RuntimeLimits().max_history_chars + 1))
        yield chunk(finish_reason="stop")

    runtime = completion_runtime([reply], supports_audio_output=False)
    async with running_runtime(runtime):
        await runtime.update({}, "open")
        async with sending_session(runtime, set()) as (transport, _):
            await runtime.append(PCM, 0, None, "append")
            done = await transport.wait_for_event("response.done")
            closed = await transport.wait_for_event("session.closed")
    assert done["response"]["status"] == "failed"
    assert closed["reason"] == "context_limit"


@pytest.mark.asyncio
@pytest.mark.parametrize("has_input_ended", [False, True])
@pytest.mark.parametrize("is_client_reading", [True, False])
async def test_the_idle_limit_waits_for_the_model_and_not_for_the_client(
    monkeypatch: pytest.MonkeyPatch, is_client_reading: bool, has_input_ended: bool
) -> None:
    """A model that thought for longer than the idle limit lost its session; a client that stops reading a reply still does."""
    ScriptedVAD.script = [
        [Emit(VADEvent.SPEECH_STARTED, 0), Emit(VADEvent.SPEECH_STOPPED, 1024)]
    ]
    monkeypatch.setattr(completion_turns, "StreamingVAD", ScriptedVAD)
    clock = FakeClock()
    monkeypatch.setattr(runtime_module, "time", clock)
    monkeypatch.setattr(asyncio, "sleep", clock.sleep)
    is_thinking = asyncio.Event()
    has_thought = asyncio.Event()

    async def reply() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="Well")
        is_thinking.set()
        await has_thought.wait()
        yield chunk(finish_reason="stop")

    async def transcript() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="question", finish_reason="stop")

    runtime = completion_runtime([reply, transcript], supports_audio_output=False)
    held_event_types = set() if is_client_reading else {"response.output_text.delta"}
    async with running_runtime(runtime):
        await runtime.update({}, "open")
        async with sending_session(runtime, held_event_types) as (transport, _):
            await runtime.append(PCM, 0, None, "append")
            if is_client_reading:
                await asyncio.wait_for(is_thinking.wait(), 5)
            else:
                await asyncio.wait_for(transport.send_started.get(), 5)
            if has_input_ended:
                await runtime.end("end")
            else:
                pass
            for _ in range(3):
                await clock.advance(runtime.limits.idle_timeout_s)
            assert (runtime.state == "OPEN") == is_client_reading
            has_thought.set()
            transport.send_releases.put_nowait(None)
            done = await transport.wait_for_event("response.done")
    assert done["response"]["status_details"]["reason"] == (
        "stop" if is_client_reading else "idle_timeout"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "held_event_type", ["response.output_text.delta", "response.output_text.done"]
)
async def test_a_close_ends_the_reply_the_client_is_receiving(
    monkeypatch: pytest.MonkeyPatch, held_event_type: str
) -> None:
    """A reply whose generation had ended lost its response.done when the session closed before the client read it."""
    ScriptedVAD.script = [
        [Emit(VADEvent.SPEECH_STARTED, 0), Emit(VADEvent.SPEECH_STOPPED, 1024)]
    ]
    monkeypatch.setattr(completion_turns, "StreamingVAD", ScriptedVAD)

    async def reply() -> AsyncIterator[CompletionStreamChunk]:
        yield chunk(text="Answer")
        yield chunk(finish_reason="stop")

    runtime = completion_runtime([reply], supports_audio_output=False)
    async with running_runtime(runtime):
        await runtime.update({}, "open")
        async with sending_session(runtime, {held_event_type}) as (transport, sender):
            await runtime.append(PCM, 0, None, "append")
            await asyncio.wait_for(transport.send_started.get(), 5)
            await runtime.close("client_closed")
            transport.send_releases.put_nowait(None)
            await asyncio.wait_for(sender, 5)
            events = transport.response_events()

    assert [event["type"] for event in events] == [
        "response.created",
        "response.output_text.delta",
        "response.output_text.done",
        "response.done",
    ]
    assert events[2]["text"] == "Answer"
    assert events[3]["response"]["status"] == "cancelled"
    assert events[3]["response"]["status_details"]["reason"] == "client_closed"
