# SPDX-License-Identifier: Apache-2.0
"""Test how the Haru runner steps conversations and keeps their state."""

from collections.abc import Iterator
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from haru.config import CodecConfig
from haru.models.vibevoice_codec import VibeVoiceCodec
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.models.haru import runner as haru_runner
from sglang_omni.models.haru.config import (
    INPUT_FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    HaruPipelineConfig,
)
from sglang_omni.models.haru.runner import (
    QUIET_FRAME_RMS,
    TURN_END_QUIET_FRAMES,
    HaruModelRunner,
    HaruSessionAdapter,
    HaruSessionState,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    SESSION_CONTROL,
    TURN_DONE,
    TURN_END_REASON,
    TURN_INTERRUPTED,
    TURN_STARTED,
    VOICE_UNIT,
    control_type,
)
from tests.unit_test.fixtures.session_outputs import control_chunk

MAX_SESSIONS = 2


class FakeBuildRunner(ModelRunner):
    def build_forward_batch(self, scheduler_output):
        batch = scheduler_output.batch_data
        forward_batch = Mock(forward_mode=batch.forward_mode)
        return forward_batch, batch, batch.forward_mode.is_extend()


class FrameRunner(HaruModelRunner, FakeBuildRunner):
    pass


def frame_batch(**overrides) -> Mock:
    fields = {
        "forward_mode": ForwardMode.EXTEND,
        "extend_lens": [1, 1],
        "prefix_lens": [225, 40],
    }
    return Mock(**(fields | overrides))


def test_live_frames_build_a_decode_forward_and_retire_as_a_prefill() -> None:
    runner = object.__new__(FrameRunner)
    batch = frame_batch()

    forward_batch, schedule_batch, is_prefill = runner.build_forward_batch(
        Mock(batch_data=batch)
    )

    assert forward_batch.forward_mode == ForwardMode.DECODE
    assert schedule_batch is batch
    assert batch.forward_mode == ForwardMode.EXTEND
    assert is_prefill


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"extend_lens": [225], "prefix_lens": [0]}, id="prompt"),
        pytest.param(
            {"extend_lens": [1, 225], "prefix_lens": [40, 0]}, id="frame-beside-prompt"
        ),
        pytest.param({"prefix_lens": [40, 0]}, id="one-position-prompt"),
    ],
)
def test_a_step_with_a_prompt_is_built_as_an_extend(overrides: dict) -> None:
    runner = object.__new__(FrameRunner)

    forward_batch, _, is_prefill = runner.build_forward_batch(
        Mock(batch_data=frame_batch(**overrides))
    )

    assert forward_batch.forward_mode == ForwardMode.EXTEND
    assert is_prefill


class FakeCodecStream:
    def __init__(self) -> None:
        self.frames = 0

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        self.frames += 1
        return waveform

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return latents

    def reset(self) -> None:
        self.frames = 0


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> Iterator[HaruSessionAdapter]:
    monkeypatch.setattr(haru_runner, "build_prompt", Mock())
    monkeypatch.setattr(haru_runner, "load_tokenizer", lambda model_path: Mock())
    monkeypatch.setattr(
        haru_runner, "open_stream", lambda codec, backend: FakeCodecStream()
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            frame_samples=8, pad_token_id=100, eop_token_id=101, eos_token_id=None
        ),
        codec=Mock(),
        device=torch.device("cpu"),
    )
    session_adapter = HaruSessionAdapter(
        Mock(model=model),
        model_path="Haru-4B",
        context_length=64,
        codec_backend="torch",
        max_sessions=MAX_SESSIONS,
    )
    yield session_adapter
    session_adapter.prompt_builder.shutdown()


def test_every_conversation_opens_on_a_reset_codec_stream(
    adapter: HaruSessionAdapter,
) -> None:
    for open_index in range(1, 2 * MAX_SESSIONS):
        sessions = [
            SessionIdentity(f"session-{slot}", open_index)
            for slot in range(MAX_SESSIONS)
        ]
        for session in sessions:
            adapter.open(session, OmniRequest(inputs=None, params={}))
        codecs = [adapter.states[session].codec for session in sessions]
        assert len({id(codec) for codec in codecs}) == MAX_SESSIONS
        assert not adapter.codec_streams
        for session, codec in zip(sessions, codecs, strict=True):
            assert codec.frames == 0
            codec.encode(torch.zeros(1, 8))
            adapter.close(session)
        assert len(adapter.codec_streams) == MAX_SESSIONS


def test_a_codec_stream_returns_once_however_its_conversation_ends(
    adapter: HaruSessionAdapter,
) -> None:
    refused = SessionIdentity("refused")
    with pytest.raises(ValueError, match="instructions"):
        adapter.open(refused, OmniRequest(inputs=None, params={"instructions": 7}))
    adapter.close(refused)
    assert len(adapter.codec_streams) == MAX_SESSIONS

    closed_twice = SessionIdentity("closed-twice")
    adapter.open(closed_twice, OmniRequest(inputs=None, params={}))
    adapter.close(closed_twice)
    adapter.close(closed_twice)
    assert len(adapter.codec_streams) == MAX_SESSIONS


def test_a_prompt_that_fails_to_build_fails_the_first_step_of_its_conversation(
    adapter: HaruSessionAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        haru_runner, "build_prompt", Mock(side_effect=RuntimeError("no voice"))
    )
    session = SessionIdentity("session")
    request = OmniRequest(inputs=None, params={})
    adapter.open(session, request)

    with pytest.raises(RuntimeError, match="no voice"):
        adapter.build(
            session,
            TimedChunk("audio", 0, 0, 0, b"", format="pcm16"),
            StagePayload(request_id="frame-0", request=request, data=None),
        )
    adapter.close(session)
    assert len(adapter.codec_streams) == MAX_SESSIONS


def test_a_torch_codec_stream_resets_outside_inference_mode_after_stepping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(haru_runner, "load_tokenizer", lambda model_path: Mock())
    codec = VibeVoiceCodec(
        CodecConfig(
            base_channels=2,
            encoder_depths=[1, 1, 1, 1, 1, 1, 1],
            decoder_depths=[1, 1, 1, 1, 1, 1, 1],
        )
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            frame_samples=codec.config.frame_samples,
            pad_token_id=100,
            eop_token_id=101,
            eos_token_id=None,
            latent_dim=64,
            lm={"vocab_size": 128},
        ),
        codec=codec,
        device=torch.device("cpu"),
        user_audio_proj=lambda latents: latents,
    )
    session_adapter = HaruSessionAdapter(
        Mock(model=model),
        model_path="Haru-4B",
        context_length=64,
        codec_backend="torch",
        max_sessions=1,
    )
    try:
        session = SessionIdentity("torch-codec-session")
        request = OmniRequest(inputs=None, params={})
        session_adapter.open(session, request)
        state = session_adapter.states[session]
        state.positions = 1
        state.previous_token = 100
        state.previous_latent = torch.zeros((1, 1, 64))
        frame = bytes(2 * codec.config.frame_samples)
        with torch.no_grad():
            session_adapter.build(
                session,
                TimedChunk("audio", 1, 0, 0, frame, format="pcm16"),
                StagePayload(request_id="frame-1", request=request, data=None),
            )
            session_adapter.close(session)
        assert len(session_adapter.codec_streams) == 1
    finally:
        session_adapter.prompt_builder.shutdown()


SPEECH_PCM = np.full(INPUT_FRAME_SAMPLES, 10 * QUIET_FRAME_RMS, dtype="<i2")
QUIET_PCM = np.full(INPUT_FRAME_SAMPLES, QUIET_FRAME_RMS - 1, dtype="<i2")


def open_state() -> HaruSessionState:
    return HaruSessionState(
        sampling=HaruPipelineConfig(model_path="Haru-4B").sampling,
        prompt=Future(),
        codec=None,
        generator=None,
        detokenizer=None,
        dry_state=None,
    )


def test_a_cancel_and_the_input_s_end_close_the_open_reply_once() -> None:
    """The pause count outlived a cancel, so the quiet after it ended a reply in which Haru had said nothing."""
    identity = SessionIdentity("session")
    emitted: list[TimedChunk] = []
    state = open_state()
    stage = object.__new__(HaruSessionAdapter)
    stage.model = SimpleNamespace(
        config=SimpleNamespace(
            frame_samples=INPUT_FRAME_SAMPLES, sample_rate=SAMPLE_RATE_HZ
        )
    )
    stage.states = {identity: state}
    stage.attach_output_stream(identity, emitted.append)

    def speak(*frames: tuple[np.ndarray, str]) -> set[int]:
        """The turns that ended while the frames were spoken."""
        ended_turns: set[int] = set()
        for pcm, text in frames:
            chunks = state.voice_frame(text, pcm, 80.0)
            state.frame_index += 1
            ended_turns |= {
                chunk.turn for chunk in chunks if control_type(chunk) == TURN_DONE
            }
        return ended_turns

    interrupt = control_chunk("interrupt")
    stage.control(identity, interrupt)
    assert emitted == []
    quiet_frames = [(QUIET_PCM, "")] * (TURN_END_QUIET_FRAMES - 1)
    assert speak((SPEECH_PCM, "Hi."), *quiet_frames) == set()
    stage.control(identity, interrupt)
    stage.control(identity, interrupt)
    assert speak(*quiet_frames, *quiet_frames) == set()
    stage.finish_input(identity, None)
    stage.finish_input(identity, None)
    assert [(chunk.turn, chunk.payload) for chunk in emitted] == [
        (1, {"type": TURN_INTERRUPTED, TURN_END_REASON: "cancelled"}),
        (2, {"type": TURN_DONE}),
    ]
    assert emitted[0].t_start_ms == pytest.approx(
        TURN_END_QUIET_FRAMES * INPUT_FRAME_SAMPLES * 1000 / SAMPLE_RATE_HZ
    )


def test_a_reply_ends_once_haru_has_been_quiet_for_2_s_after_speaking() -> None:
    """A call kept one reply, so nothing marked where one of Haru's turns ended."""
    state = open_state()
    speech_pcm, quiet_pcm = SPEECH_PCM, QUIET_PCM
    ended: list[TimedChunk] = []

    def frame(pcm: np.ndarray, text: str = "") -> list[str]:
        chunks = state.voice_frame(text, pcm, 80.0)
        state.frame_index += 1
        ended.extend(
            chunk
            for chunk in chunks
            if chunk.format == SESSION_CONTROL and chunk.payload["type"] == TURN_DONE
        )
        return [
            chunk.payload["type"] if chunk.format == SESSION_CONTROL else chunk.format
            for chunk in chunks
        ]

    # Quiet audio before Haru first speaks does not end the reply it opened.
    assert frame(quiet_pcm) == [TURN_STARTED, VOICE_UNIT]
    for _ in range(2 * TURN_END_QUIET_FRAMES):
        assert frame(quiet_pcm) == [VOICE_UNIT]
    assert frame(speech_pcm, "Hi, how are you?") == [VOICE_UNIT, VOICE_UNIT]
    # Speech that outlasts its text, and a pause under 2 s, stay in the turn.
    for _ in range(2 * TURN_END_QUIET_FRAMES):
        assert frame(speech_pcm) == [VOICE_UNIT]
    for _ in range(TURN_END_QUIET_FRAMES - 1):
        assert frame(quiet_pcm) == [VOICE_UNIT]
    assert frame(speech_pcm) == [VOICE_UNIT]
    for _ in range(TURN_END_QUIET_FRAMES - 1):
        assert frame(quiet_pcm) == [VOICE_UNIT]
    assert frame(quiet_pcm) == [VOICE_UNIT, TURN_DONE]
    assert [(chunk.turn, chunk.payload[TURN_END_REASON]) for chunk in ended] == [
        (1, "pause")
    ]
    # The next reply stays open through quiet audio until Haru speaks again.
    assert frame(quiet_pcm) == [TURN_STARTED, VOICE_UNIT]
    for _ in range(2 * TURN_END_QUIET_FRAMES):
        assert frame(quiet_pcm) == [VOICE_UNIT]
    assert state.turn == 2 and state.is_turn_open
