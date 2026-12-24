# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import io
import threading
import wave
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import silero_vad

from sglang_omni.audio.vad import (
    VAD_FRAME_SAMPLES,
    VAD_SAMPLE_RATE,
    Emit,
    SileroSpeechModel,
    StreamingVAD,
    VADConfig,
    VADEvent,
    offsets_to_ms,
)
from sglang_omni.serve.realtime.audio_buffer import RealtimeAudioBuffer
from sglang_omni.serve.realtime.completion_turns import CompletionTurnAdapter
from sglang_omni.serve.realtime.output import SpeechStarted, SpeechStopped
from sglang_omni.serve.realtime.types import Unit
from tests.unit_test.fixtures.realtime_fakes import read_at_once

BOUNDARY = ["speech_started", "speech_stopped", "speech_started"]


def make_pcm(frames: int, amp: int = 0) -> bytes:
    return amp.to_bytes(2, "little", signed=True) * (VAD_FRAME_SAMPLES * frames)


def wav_pcm(uri: str) -> bytes:
    with wave.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])), "rb") as wf:
        return wf.readframes(wf.getnframes())


def wav_samples(uri: str) -> int:
    return len(wav_pcm(uri)) // 2


def speechish(frames: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    t = np.arange(frames * VAD_FRAME_SAMPLES) / VAD_SAMPLE_RATE
    f0 = 120.0 + 10.0 * np.sin(2 * np.pi * 3 * t)
    x = (
        0.4 * np.sin(2 * np.pi * f0 * t)
        + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.15 * np.sin(2 * np.pi * 3 * f0 * t)
        + 0.08 * np.sin(2 * np.pi * 800 * t)
        + 0.05 * rng.normal(0.0, 1.0, t.size)
    )
    x = np.clip(x * (0.5 + 0.5 * np.sin(2 * np.pi * 5 * t)), -1.0, 1.0)
    return (x * 30000).astype(np.int16).tobytes()


class FakeVAD:
    def __init__(self, emits: list[Emit]) -> None:
        self.emits = list(emits)
        self.reset_calls = 0

    def process(self, pcm_bytes: bytes) -> list[Emit]:
        out, self.emits = self.emits, []
        return out

    def reset(self) -> None:
        self.reset_calls += 1


async def empty(*_a: Any, **_k: Any):
    if False:  # pragma: no cover
        yield None


async def stop(adapter: CompletionTurnAdapter) -> None:
    adapter.closed = True
    if adapter.queue_drainer is not None and not adapter.queue_drainer.done():
        adapter.queue_drainer.cancel()
        await asyncio.gather(adapter.queue_drainer, return_exceptions=True)


def make_adapter(
    vad: FakeVAD | None = None,
) -> tuple[CompletionTurnAdapter, list[tuple[str, str]]]:
    commits: list[tuple[str, str]] = []
    client = MagicMock()
    client.abort = AsyncMock()
    client.completion_stream = MagicMock(side_effect=empty)
    if vad is None:
        adapter = CompletionTurnAdapter(client, model_name="m", smart_turn_model=None)
    else:
        with patch(
            "sglang_omni.serve.realtime.completion_turns.StreamingVAD",
            return_value=vad,
        ):
            adapter = CompletionTurnAdapter(
                client, model_name="m", smart_turn_model=None
            )
    adapter.session_id = "s"
    read_at_once(adapter)
    put_nowait = adapter.response_queue.put_nowait

    def record(item: tuple[str, str]) -> None:
        commits.append(item)
        put_nowait(item)

    adapter.response_queue.put_nowait = record  # type: ignore[method-assign]
    return adapter, commits


async def append(adapter: CompletionTurnAdapter, pcm: bytes) -> None:
    await adapter.process(Unit(0, 0, pcm, len(pcm) // 2))


def speech_events(
    adapter: CompletionTurnAdapter,
) -> list[SpeechStarted | SpeechStopped]:
    return [
        event
        for event, _ in adapter.output_sink.outputs
        if isinstance(event, (SpeechStarted, SpeechStopped))
    ]


def kinds(adapter: CompletionTurnAdapter) -> list[str]:
    return [
        "speech_started" if isinstance(event, SpeechStarted) else "speech_stopped"
        for event in speech_events(adapter)
    ]


@pytest.mark.asyncio
async def test_adjacent_turn_retains_suffix_and_second_commit():
    stop1 = VAD_FRAME_SAMPLES
    start2 = 4 * VAD_FRAME_SAMPLES
    stop2 = 5 * VAD_FRAME_SAMPLES
    vad = FakeVAD(
        [
            Emit(VADEvent.SPEECH_STARTED, 0),
            Emit(VADEvent.SPEECH_STOPPED, stop1),
            Emit(VADEvent.SPEECH_STARTED, start2),
        ]
    )
    adapter, commits = make_adapter(vad)
    second = make_pcm(1, 9000)
    await append(adapter, make_pcm(1, 12000) + make_pcm(3) + second + make_pcm(1))

    assert kinds(adapter) == BOUNDARY
    assert vad.reset_calls == 0 and len(commits) == 1
    assert wav_samples(commits[0][1]) == stop1
    assert adapter.buffer_origin_samples == stop1 and adapter.vad_origin_samples == 0
    assert second in bytes(adapter.audio_buffer.buf)

    started = [e for e in speech_events(adapter) if isinstance(e, SpeechStarted)]
    stopped = [e for e in speech_events(adapter) if isinstance(e, SpeechStopped)][0]
    assert started[0].audio_start_ms == 0
    assert stopped.audio_end_ms == offsets_to_ms(stop1)
    assert started[1].audio_start_ms == offsets_to_ms(start2)

    vad.emits = [Emit(VADEvent.SPEECH_STOPPED, stop2)]
    await append(adapter, make_pcm(1))
    assert len(commits) == 2
    assert commits[0][0] != commits[1][0]
    assert wav_samples(commits[1][1]) == stop2 - start2
    assert adapter.buffer_origin_samples == stop2 and vad.reset_calls == 0
    await stop(adapter)


@pytest.fixture
def deterministic_vad_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep real frame accounting and boundaries; do not classify synthetic tones."""
    monkeypatch.setattr(
        SileroSpeechModel,
        "predict",
        lambda self, frame, sample_rate: float(np.any(frame)),
    )


@pytest.mark.asyncio
async def test_silero_silence_threshold_across_appends(deterministic_vad_frames):
    """Silence threshold can accumulate across client appends (network streaming)."""
    first = speechish(5, seed=0)
    second = speechish(5, seed=1)
    adapter, commits = make_adapter()
    reset_calls = 0
    orig_reset = adapter.vad.reset

    def counting_reset() -> None:
        nonlocal reset_calls
        reset_calls += 1
        orig_reset()

    adapter.vad.reset = counting_reset  # type: ignore[method-assign]

    await append(adapter, first + make_pcm(15))
    assert kinds(adapter) == [BOUNDARY[0]]
    assert commits == [] and reset_calls == 0

    await append(adapter, make_pcm(1) + second)
    assert kinds(adapter) == BOUNDARY
    assert len(commits) == 1 and reset_calls == 0
    assert adapter.vad_origin_samples == 0
    assert second in bytes(adapter.audio_buffer.buf)

    await append(adapter, make_pcm(16))
    assert len(commits) == 2 and reset_calls == 0
    assert second in wav_pcm(commits[1][1])
    await stop(adapter)


def test_vad_streams_share_one_silero_session_but_not_its_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every realtime session loaded its own Silero ONNX session; streams now share one and still score independently."""
    loads = 0
    load_silero_vad = silero_vad.load_silero_vad

    def counting_load(**kwargs: Any) -> Any:
        nonlocal loads
        loads += 1
        return load_silero_vad(**kwargs)

    monkeypatch.setattr(silero_vad, "load_silero_vad", counting_load)
    frames = (
        np.frombuffer(speechish(8), dtype="<i2").astype(np.float32) / 32768.0
    ).reshape(-1, VAD_FRAME_SAMPLES)
    silence = np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)
    alone, listener, bystander = (StreamingVAD(VADConfig()) for _ in range(3))

    expected = [alone.model.predict(frame, VAD_SAMPLE_RATE) for frame in frames]
    interleaved = []
    for frame in frames:
        interleaved.append(listener.model.predict(frame, VAD_SAMPLE_RATE))
        bystander.model.predict(silence, VAD_SAMPLE_RATE)

    assert loads == 1
    assert max(expected) > 0.5
    assert interleaved == expected


def test_tail_zero_returns_empty_bytes():
    buf = RealtimeAudioBuffer()
    buf.buf.extend(make_pcm(2, 1000))
    assert buf.tail(0) == b""
    assert buf.tail(2) == bytes(buf.buf[-2:])


@pytest.mark.asyncio
async def test_empty_append_does_not_advance_after_partial_commit(
    deterministic_vad_frames,
):
    """Empty append must not re-feed retained suffix through VAD."""
    second = speechish(5, seed=1)
    adapter, commits = make_adapter()
    await append(adapter, speechish(5, seed=0) + make_pcm(16) + second)

    assert kinds(adapter) == BOUNDARY and len(commits) == 1
    assert not adapter.audio_buffer.is_empty()
    samples_before = adapter.vad.samples_consumed
    origin_before = adapter.buffer_origin_samples
    retained = bytes(adapter.audio_buffer.buf)

    await append(adapter, b"")

    assert adapter.vad.samples_consumed == samples_before
    assert adapter.buffer_origin_samples == origin_before
    assert bytes(adapter.audio_buffer.buf) == retained
    assert len(commits) == 1
    await stop(adapter)


@pytest.mark.asyncio
async def test_clear_resets_vad_timeline():
    vad = FakeVAD([])
    adapter, _ = make_adapter(vad)
    adapter.audio_buffer.append_bytes(make_pcm(2, 1000))
    assert await adapter.clear() == 0
    assert adapter.audio_buffer.is_empty()
    assert (
        adapter.buffer_origin_samples
        == adapter.vad_origin_samples
        == 2 * VAD_FRAME_SAMPLES
    )
    assert vad.reset_calls == 1


class HeldVAD(FakeVAD):
    """Holds the detector's thread inside a call until the test lets it go."""

    def __init__(self, emits: list[Emit]) -> None:
        super().__init__(emits)
        self.is_reading = threading.Event()
        self.may_return = threading.Event()

    def process(self, pcm_bytes: bytes) -> list[Emit]:
        self.is_reading.set()
        assert self.may_return.wait(5)
        return super().process(pcm_bytes)


@pytest.mark.asyncio
async def test_a_clear_waits_for_the_detector_to_place_the_audio_before_it():
    """A clear that came while the detector read emptied the buffer first, and the speech found in the cleared audio then opened an utterance."""
    vad = HeldVAD([Emit(VADEvent.SPEECH_STARTED, 0)])
    adapter, commits = make_adapter(vad)
    appending = asyncio.create_task(append(adapter, make_pcm(2, 1000)))
    await asyncio.to_thread(vad.is_reading.wait, 5)
    clearing = asyncio.create_task(adapter.clear())
    await asyncio.sleep(0)
    vad.may_return.set()
    await asyncio.gather(appending, clearing)
    assert kinds(adapter) == ["speech_started"]
    assert adapter.utterance_start_byte is None
    assert adapter.audio_buffer.is_empty() and vad.reset_calls == 1
    assert commits == []


@pytest.mark.asyncio
async def test_a_minute_of_silence_does_not_overflow_the_turn_buffer():
    """Audio between turns no longer piles up until the buffer overflows and drops the session."""
    adapter, commits = make_adapter(FakeVAD([]))
    unit = make_pcm(25)
    unit_samples = 25 * VAD_FRAME_SAMPLES
    for _ in range(61 * VAD_SAMPLE_RATE // unit_samples + 1):
        await append(adapter, unit)
    assert adapter.audio_buffer.num_samples < 2 * len(unit) // 2
    assert commits == []
    await stop(adapter)


@pytest.mark.asyncio
async def test_an_utterance_after_long_silence_commits_its_own_audio(
    deterministic_vad_frames,
):
    speech = speechish(5, seed=0)
    adapter, commits = make_adapter()
    for _ in range(40):
        await append(adapter, make_pcm(25))
    await append(adapter, speech + make_pcm(16))
    assert len(commits) == 1
    committed = wav_pcm(commits[0][1])
    assert speech in committed
    assert len(committed) <= len(speech) + len(make_pcm(16))
    await stop(adapter)


@pytest.mark.asyncio
async def test_an_utterance_keeps_the_speech_its_minimum_duration_waited_for(
    deterministic_vad_frames,
):
    speech = speechish(20, seed=0)
    adapter, commits = make_adapter()
    turn_detection = {"prefix_padding_ms": 0, "min_speech_duration_ms": 480}
    await adapter.update({"audio": {"input": {"turn_detection": turn_detection}}}, 0)
    await append(adapter, make_pcm(25))
    frame_bytes = len(make_pcm(1))
    for start in range(0, len(speech), frame_bytes):
        await append(adapter, speech[start : start + frame_bytes])
    await append(adapter, make_pcm(16))
    assert len(commits) == 1
    assert wav_pcm(commits[0][1]).startswith(speech)
    await stop(adapter)
