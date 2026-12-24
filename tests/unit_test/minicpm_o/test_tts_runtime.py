# SPDX-License-Identifier: Apache-2.0
"""Vocoder sessions: shared per-voice stream caches, turn resets and failed opens."""

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.minicpm_o.components import tts_runtime as tts_runtime_module
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import StreamChunk
from sglang_omni.models.minicpm_o.components.tts_runtime import (
    CODEC_CHUNK_SIZE,
    MiniCPMOVocoderRuntime,
    SynthesisRequest,
)
from sglang_omni.models.minicpm_o.native_stages import SpeechHooks
from sglang_omni.models.minicpm_o.routing import DELEGATE_FUNCTION_NAME
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    REPLY_TRUNCATED,
    SESSION_CONTROL,
    TURN_DONE,
    TURN_END_REASON,
    TURN_STARTED,
    VOICE_UNIT,
)
from sglang_omni.scheduling.session import ChunkEmitter, SessionAppend, SessionContext
from sglang_omni.scheduling.speaker_cache import estimate_cache_bytes

PRE_LOOKAHEAD = 3


class FakeToken2Wav:
    """Counts stream prefills; streaming writes into the caches it is given."""

    def __init__(self) -> None:
        self.flow = SimpleNamespace(pre_lookahead_len=PRE_LOOKAHEAD)
        self.device = torch.device("cpu")
        self.opened = 0

    def open_stream(self, prompt: tuple[torch.Tensor, ...]) -> tuple[dict, dict]:
        self.opened += 1
        return {"estimator_attention_cache": torch.zeros(64)}, {
            "speech": torch.zeros(16)
        }

    def stream_batch(
        self, chunks: list[StreamChunk]
    ) -> list[tuple[bytes, tuple[dict, dict]]]:
        for chunk in chunks:
            chunk.caches[0]["estimator_attention_cache"].add_(1)
        return [(b"\0\0" * 100, chunk.caches) for chunk in chunks]


class FakeCode2Wav:
    """Stands in for the reference cache of MiniCPMOCode2Wav."""

    def __init__(self) -> None:
        self.token2wav = FakeToken2Wav()
        self.decode_stream = torch.cpu.current_stream()
        self.prepared: list[bytes] = []

    def resolve_reference_key(self, reference: bytes) -> tuple[str, bytes]:
        return f"bytes:{reference.hex()}", reference

    def prepare_references(self, references: list[bytes]) -> list[tuple]:
        if b"invalid" in references:
            raise ValueError("invalid audio")
        else:
            pass
        self.prepared.extend(references)
        return [(torch.zeros(4), torch.zeros(4), torch.ones(8), torch.zeros(1, 6, 80))]


def test_voice_cache_lifecycle() -> None:
    code2wav = FakeCode2Wav()
    runtime = MiniCPMOVocoderRuntime(
        code2wav, max_state_bytes_per_session=1 << 30, max_open_sessions=2
    )

    first = runtime.open_session("a", reference_audio=b"voice-1")
    second = runtime.open_session("b", reference_audio=b"voice-1")
    other = runtime.open_session("c", reference_audio=b"voice-2")

    assert code2wav.prepared == [b"voice-1", b"voice-2"]
    assert code2wav.token2wav.opened == 2
    assert first.speaker is second.speaker and other.speaker is not first.speaker
    assert (
        first.caches[0]["estimator_attention_cache"].data_ptr()
        != second.caches[0]["estimator_attention_cache"].data_ptr()
    )
    shared = estimate_cache_bytes(first.speaker.base_caches)
    own = estimate_cache_bytes((first.caches, first.pending_codec_token_ids))
    assert runtime.held("a").bytes == own + shared
    assert runtime.held("b").bytes == own + shared

    runtime.close_session("a")
    assert runtime.held("b").bytes == own + shared
    runtime.close_session("b")
    runtime.close_session("c")
    with pytest.raises(ValueError, match="invalid audio"):
        runtime.open_session("d", reference_audio=b"invalid")
    assert not runtime.speakers and not runtime.sessions


@pytest.mark.parametrize(("has_existing_session",), [(False,), (True,)])
def test_failed_cache_clone_leaves_no_speaker_owner(
    monkeypatch: pytest.MonkeyPatch, has_existing_session: bool
) -> None:
    runtime = MiniCPMOVocoderRuntime(
        FakeCode2Wav(), max_state_bytes_per_session=1 << 30, max_open_sessions=2
    )
    if has_existing_session:
        runtime.open_session("existing", reference_audio=b"voice")
    else:
        pass

    with monkeypatch.context() as patch:
        patch.setattr(
            tts_runtime_module,
            "clone_caches",
            Mock(
                spec=tts_runtime_module.clone_caches,
                side_effect=torch.OutOfMemoryError("cache clone failed"),
            ),
        )
        with pytest.raises(torch.OutOfMemoryError, match="cache clone failed"):
            runtime.open_session("failed", reference_audio=b"voice")
    if has_existing_session:
        runtime.close_session("existing")
    else:
        pass

    assert not runtime.speakers and not runtime.sessions
    runtime.open_session("recovered", reference_audio=b"voice")
    runtime.close_session("recovered")
    assert not runtime.speakers and not runtime.sessions


def test_turn_reset_restores_untouched_prompt_caches() -> None:
    runtime = MiniCPMOVocoderRuntime(
        FakeCode2Wav(), max_state_bytes_per_session=1 << 30, max_open_sessions=2
    )
    state = runtime.open_session("a", reference_audio=b"voice")
    runtime.open_session("b", reference_audio=b"voice")

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="a",
                    codec_token_ids=[1] * (CODEC_CHUNK_SIZE + PRE_LOOKAHEAD),
                    is_turn_start=True,
                    end_of_turn=False,
                )
            ]
        )
    )
    assert state.caches[0]["estimator_attention_cache"].sum() > 0
    assert state.speaker.base_caches[0]["estimator_attention_cache"].sum() == 0

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="a",
                    codec_token_ids=[],
                    is_turn_start=False,
                    end_of_turn=True,
                )
            ]
        )
    )
    assert state.caches[0]["estimator_attention_cache"].sum() == 0


def open_speech_hooks(
    *, stream_decode_chunks: bool, deliver_partial_audio: bool
) -> SpeechHooks:
    runtime = MiniCPMOVocoderRuntime(
        FakeCode2Wav(), max_state_bytes_per_session=1 << 30, max_open_sessions=2
    )
    hooks = SpeechHooks(
        runtime,
        b"voice",
        gather_window_ms=0,
        stream_decode_chunks=stream_decode_chunks,
        deliver_partial_audio=deliver_partial_audio,
    )
    hooks.open(SessionIdentity("session"), OmniRequest(inputs=None))
    return hooks


def final_speech_unit(emit: ChunkEmitter) -> SessionAppend:
    """The last unit of a reply, whose speech takes three decode rounds."""
    payload = StagePayload(
        request_id="unit",
        request=OmniRequest(inputs=None),
        data={
            "ends_previous_turn": False,
            "end_of_turn": True,
            "codec_tokens": [1] * (2 * CODEC_CHUNK_SIZE),
            "speech_turn_start": False,
            "text": "hello",
            "delegates": ["weather in Nanjing"],
            "is_speech_cut": True,
            "is_listen": False,
        },
    )
    return SessionAppend(
        chunk=TimedChunk("audio", 0, 1000, 1, None, eos=True),
        payload=payload,
        context=SessionContext(
            session_identity=SessionIdentity("session"), cancelled=Event(), emit=emit
        ),
    )


@pytest.mark.parametrize("deliver_partial_audio", [False, True])
def test_a_unit_that_fails_between_its_chunks_leaves_only_chunks_delivered_as_made(
    deliver_partial_audio: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks = open_speech_hooks(
        stream_decode_chunks=True, deliver_partial_audio=deliver_partial_audio
    )
    decode = hooks.runtime.token2wav.stream_batch
    outputs: list[TimedChunk] = []

    def fail_second_round(chunks: list[StreamChunk]) -> list[tuple[bytes, tuple]]:
        monkeypatch.setattr(
            hooks.runtime.token2wav,
            "stream_batch",
            Mock(side_effect=torch.OutOfMemoryError("decode failed")),
        )
        return decode(chunks)

    monkeypatch.setattr(hooks.runtime.token2wav, "stream_batch", fail_second_round)

    with pytest.raises(torch.OutOfMemoryError, match="decode failed"):
        hooks.append_batch([final_speech_unit(outputs.append)])

    is_heard = any(chunk.format == VOICE_UNIT for chunk in outputs)
    assert is_heard is deliver_partial_audio


@pytest.mark.parametrize(
    ("stream_decode_chunks", "deliver_partial_audio", "rounds_before_each_chunk"),
    [(False, False, [3]), (True, True, [1, 2, 3]), (True, False, [3, 3, 3])],
)
def test_speech_unit_pcm_and_final_markers(
    stream_decode_chunks: bool,
    deliver_partial_audio: bool,
    rounds_before_each_chunk: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hooks = open_speech_hooks(
        stream_decode_chunks=stream_decode_chunks,
        deliver_partial_audio=deliver_partial_audio,
    )
    runtime = hooks.runtime
    stream_batch = Mock(wraps=runtime.token2wav.stream_batch)
    monkeypatch.setattr(runtime.token2wav, "stream_batch", stream_batch)
    outputs: list[tuple[TimedChunk, int]] = []

    def emit(chunk: TimedChunk) -> None:
        outputs.append((chunk, stream_batch.call_count))

    append = final_speech_unit(emit)
    payload = append.payload

    assert hooks.append_batch([append]) == [payload]
    assert payload.data is None
    assert [
        round_count for chunk, round_count in outputs if chunk.format == VOICE_UNIT
    ] == rounds_before_each_chunk
    emitted = [chunk for chunk, _ in outputs]
    chunks = [chunk for chunk in emitted if chunk.format == VOICE_UNIT]
    assert [
        (chunk.format, chunk.payload) for chunk in emitted if chunk.format != VOICE_UNIT
    ] == [
        (SESSION_CONTROL, {"type": TURN_STARTED}),
        (
            SESSION_CONTROL,
            {"type": TURN_DONE, REPLY_TRUNCATED: True, TURN_END_REASON: "input_end"},
        ),
    ]
    assert emitted[0].format == SESSION_CONTROL and emitted[-2] is chunks[-1]
    assert b"".join(chunk.payload["pcm"] for chunk in chunks) == bytes(600)
    assert "".join(chunk.payload["text"] for chunk in chunks) == "hello"
    assert chunks[-1].payload["calls"] == [
        {"name": DELEGATE_FUNCTION_NAME, "arguments": {"task": "weather in Nanjing"}}
    ]
    assert not any(chunk.payload["calls"] for chunk in chunks[:-1])
    assert [chunk.payload["is_partial"] for chunk in chunks] == (
        [True, True, False] if stream_decode_chunks else [False]
    )
    assert [chunk.seq for chunk in chunks] == [1] * len(chunks)
    assert all(chunk.turn == 0 for chunk in chunks)
    assert sum(chunk.duration_ms for chunk in chunks) == pytest.approx(12.5)
    assert chunks[0].t_start_ms == 0
    for previous, current in zip(chunks, chunks[1:]):
        assert current.t_start_ms == pytest.approx(
            previous.t_start_ms + previous.duration_ms
        )
        assert not previous.eos
    assert chunks[-1].eos
    assert not runtime.sessions["session"].has_pending_turn
