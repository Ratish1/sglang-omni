# SPDX-License-Identifier: Apache-2.0
"""The vocoder tells the thinker, along the graph's control edge, whether it speaks, and the thinker decides each unit by the latest report."""

import threading
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.amphionlive.config import AmphionLive17BPipelineConfig
from sglang_omni.models.amphionlive.frame_payloads import TALKER_SPEAKING_CONTROL_TYPE
from sglang_omni.models.amphionlive.reply_text import ActiveReplyState
from sglang_omni.models.amphionlive.session_adapters import AmphionLiveThinkerAdapter
from sglang_omni.models.amphionlive.talker_utils import FRAMES_PER_PATCH
from sglang_omni.models.amphionlive.thinker_state import (
    AmphionLiveSessionState,
    TalkerReport,
)
from sglang_omni.models.amphionlive.vocoder import SpeechVocoder
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.proto.streams import INTERRUPT, control_type, session_control
from sglang_omni.scheduling.message import IncomingMessage

IDENTITY = SessionIdentity("live")
SPEECH_ROUTE = ("talker", "vocoder")
PATCH = b"\x01\x00" * 960
FRAME = {
    "reply_id": None,
    "reply_started": False,
    "reply_text_delta": "",
    "reply_text": "",
    "reply_finished": False,
    "reply_done_reason": None,
    "previous_reply_finished": False,
    "previous_reply_text": "",
    "previous_reply_done_reason": None,
    "yield_fired": False,
    "tool_calls": [],
}


class Speech:
    """The model's own vocoder without its decoder: the test says what each frame decodes to."""

    def __init__(self) -> None:
        codec = SimpleNamespace(
            device=torch.device("cpu"), sample_rate=48_000, lock=threading.RLock()
        )
        self.vocoder = SpeechVocoder(codec, optimize=False)
        self.vocoder.lead_trim_samples = 0
        self.vocoder.output_sample_rate_hz = 48_000
        self.vocoder.parked = {}
        self.vocoder.playout = {}
        self.vocoder.capped_reply_ids = {}
        self.vocoder.reported_speaking = {}
        self.frame_index = 0

    def speak(self, pcm: bytes = b"", *, ends: str | None = None, **frame: object):
        request_id = f"unit-{self.frame_index}"
        payload = {**FRAME, "frame_index": self.frame_index, **frame}
        chunk = TimedChunk(
            "audio", self.frame_index * 80, 80, self.frame_index, payload
        )
        self.vocoder.session_appends[request_id] = SessionOperation(
            "append", IDENTITY, SPEECH_ROUTE, chunk
        )
        self.vocoder.session_unit_audio_ms[request_id] = 0.0
        state = self.vocoder.create_stream_state(request_id)
        self.vocoder.stream_states[request_id] = state
        state.reason = ends or state.reason
        self.vocoder.packet(request_id, pcm)
        if state.reason is None and state.reply_id is not None:
            self.vocoder.parked[IDENTITY] = state
        else:
            pass
        self.frame_index += 1

    def interrupt(self, turn: int) -> None:
        operation = SessionOperation(
            "control", IDENTITY, SPEECH_ROUTE, session_control(INTERRUPT, 0, 0, turn)
        )
        request = OmniRequest(
            None, metadata={SESSION_METADATA_KEY: operation.to_dict()}
        )
        payload = StagePayload("interrupt", request, None)
        self.vocoder.answer_session_operation(
            IncomingMessage("interrupt", "new_request", payload), {"controlled": True}
        )

    def reports(self) -> list[tuple[bool, int | None]]:
        chunks = []
        while not self.vocoder.outbox.empty():
            message = self.vocoder.outbox.get_nowait()
            if message.type == "stream":
                chunks.append(TimedChunk.from_dict(message.data))
            else:
                pass
        return [
            (chunk.payload["talker_speaking"], chunk.payload["reply_id"])
            for chunk in chunks
            if control_type(chunk) == TALKER_SPEAKING_CONTROL_TYPE
        ]


@pytest.fixture
def thinker() -> AmphionLiveThinkerAdapter:
    adapter = AmphionLiveThinkerAdapter(
        model=None,
        heads=None,
        spec=SimpleNamespace(fusion_window_frames=1),
        layout=None,
        tokenizer=SimpleNamespace(bos_token_id=None),
        context_length=64,
        prefill_coalesce_wait_ms=0.0,
    )
    adapter.states[IDENTITY] = AmphionLiveSessionState(
        decode_preset=None,
        system_ids=[],
        previous_token_id=0,
        idle_pause=False,
        replay_barge_in=False,
    )
    adapter.talker_reports[IDENTITY] = TalkerReport()
    return adapter


def report(thinker: AmphionLiveThinkerAdapter, speaking: bool, reply_id: int | None):
    thinker.control(
        IDENTITY,
        session_control(
            TALKER_SPEAKING_CONTROL_TYPE,
            0,
            0,
            None,
            talker_speaking=speaking,
            reply_id=reply_id,
        ),
    )


def start_unit(thinker: AmphionLiveThinkerAdapter) -> AmphionLiveSessionState:
    chunk = TimedChunk("audio", 0, 80, 0, b"")
    payload = StagePayload("unit", OmniRequest(None), {"encoder_frame": None})
    thinker.prepare_unit(IDENTITY, chunk, payload)
    return thinker.states[IDENTITY]


def test_the_speech_node_reports_to_the_node_of_the_thinker():
    graph = AmphionLive17BPipelineConfig(model_path="bundle").session_graph()

    targets = graph.control_targets("speech", TALKER_SPEAKING_CONTROL_TYPE)

    assert [name for name, _ in targets] == ["input_route"]
    assert not graph.control_targets("input", TALKER_SPEAKING_CONTROL_TYPE)


def test_the_vocoder_reports_each_change_of_its_speech_once():
    speech = Speech()
    speech.speak(PATCH, ends="eos", reply_id=1, reply_started=True)
    for _ in range(FRAMES_PER_PATCH + 1):
        speech.speak()
    speech.speak(PATCH, reply_id=2, reply_started=True)

    assert speech.reports() == [(True, 1), (True, None), (False, None), (True, 2)]


def test_an_interrupt_makes_the_vocoder_report_anew():
    speech = Speech()
    speech.speak(PATCH, ends="eos", reply_id=1, reply_started=True)
    for _ in range(FRAMES_PER_PATCH):
        speech.speak()
    assert speech.reports()[-1] == (False, None)

    speech.interrupt(1)
    speech.speak()

    assert speech.reports() == [(False, None)]


def test_a_stop_between_two_units_does_not_retire_the_reply_that_speaks_next(thinker):
    state = thinker.states[IDENTITY]
    report(thinker, True, 1)
    start_unit(thinker)
    state.active_reply = ActiveReplyState(reply_id=2, start_frame=3, text_finished=True)

    report(thinker, False, None)
    report(thinker, True, 2)
    start_unit(thinker)

    assert state.talker_speaking
    assert state.active_reply is not None and state.active_reply.reply_id == 2


def test_the_reply_retires_with_the_first_unit_after_its_speech_stopped(thinker):
    state = thinker.states[IDENTITY]
    state.active_reply = ActiveReplyState(reply_id=1, start_frame=0, text_finished=True)
    report(thinker, True, 1)
    start_unit(thinker)

    report(thinker, False, None)
    assert state.active_reply is not None
    start_unit(thinker)

    assert not state.talker_speaking
    assert state.active_reply is None
