# SPDX-License-Identifier: Apache-2.0
"""The /v1/realtime deployment: what it grants, what it opens, the events it sends."""

import asyncio
import base64
from collections.abc import AsyncIterator
from typing import Literal

import pytest
from fastapi.testclient import TestClient

from sglang_omni.client.client import Client
from sglang_omni.models.personaplex.architecture import SAMPLE_RATE, SAMPLES_PER_FRAME
from sglang_omni.models.personaplex.config import (
    PersonaPlexPipelineConfig,
    PersonaPlexSessionPipelineConfig,
    PersonaPlexSessionSampling,
    Variants,
)
from sglang_omni.models.personaplex.realtime import (
    build_session_request,
    create_realtime_deployment,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    ChunkPayload,
    OutputChunk,
    ReleaseObserver,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import (
    CONTROL,
    SESSION_CONTROL,
    SESSION_REPLY_TURN,
    TURN_DONE,
    TURN_STARTED,
    VOICE_UNIT,
)
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.realtime.session_bridge import SessionBridge
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.session_client import WakingQueue, queue_taker

CALL = SessionIdentity("call")
UNIT_BYTES = SAMPLES_PER_FRAME * 2


@pytest.fixture
def model_dir(tmp_path):
    (tmp_path / "voices").mkdir()
    for voice in ("NATF2", "NATM1"):
        (tmp_path / "voices" / f"{voice}.pt").write_bytes(b"")
    return str(tmp_path)


def test_the_deployment_takes_24khz_audio_in_80ms_units_up_to_max_sessions_calls(
    model_dir,
):
    client = Client(None)
    config = PersonaPlexSessionPipelineConfig(model_path=model_dir, max_sessions=2)
    # Note (wilsonzheng0327): Called the way the launcher calls it.
    deployment = import_string(config.realtime_deployment_factory)(client, config)
    capabilities = deployment.capabilities
    assert capabilities.input_sample_rate_hz == SAMPLE_RATE
    assert capabilities.output_sample_rate_hz == SAMPLE_RATE
    assert capabilities.native_unit_ms == 80
    assert capabilities.native_unit_bytes == UNIT_BYTES
    assert capabilities.tail_policy == "pad"
    assert capabilities.voices == ("NATF2", "NATM1")
    assert set(capabilities.sampling_parameters) >= {"temperature", "audio_top_k"}
    # Note (ruoyu): The adapter answers response.cancel with not_supported, so a page must treat its stop button as a local mute.
    assert capabilities.supports_cancel is False
    assert deployment.max_connections == 2

    first, second = deployment.adapter_factory(), deployment.adapter_factory()
    assert isinstance(first, SessionBridge)
    assert first.client is client
    assert first.response is not second.response


def test_only_the_session_variant_serves_and_needs_realtime():
    assert Variants["session"] is PersonaPlexSessionPipelineConfig
    assert Variants["offline"] is PersonaPlexPipelineConfig
    assert PersonaPlexPipelineConfig.realtime_deployment_factory is None
    assert PersonaPlexSessionPipelineConfig.is_realtime_only
    assert not PersonaPlexPipelineConfig.is_realtime_only


def test_session_settings_override_the_deployment_for_that_session_only(model_dir):
    config = PersonaPlexSessionPipelineConfig(
        model_path=model_dir,
        voice="NATM1",
        instructions="Be kind.",
        sampling=PersonaPlexSessionSampling(temperature=0.5, seed=3),
    )
    session = {
        "instructions": "Be brief.",
        "sglang": {"voice": "NATF2", "sampling": {"temperature": 0.9}},
    }
    assert build_session_request(config, session).params == {
        "temperature": 0.9,
        "seed": 3,
        "voice": "NATF2",
        "instructions": "Be brief.",
    }
    assert build_session_request(config, {}).params == {
        "temperature": 0.5,
        "seed": 3,
        "voice": "NATM1",
        "instructions": "Be kind.",
    }
    default = PersonaPlexSessionPipelineConfig(model_path=model_dir)
    assert build_session_request(default, {}).params == {}


class ScriptedPipeline:
    """Stands in for the coordinator: each unit comes back as code2wav emits it."""

    def __init__(self) -> None:
        self.opened: list[OmniRequest] = []
        self.appended: list[TimedChunk] = []
        self.outputs: asyncio.Queue[OutputChunk | None] = WakingQueue()
        self.is_turn_open = False

    def health(self) -> dict[str, bool]:
        return {"running": True}

    async def open_session(
        self,
        request: OmniRequest,
        *,
        limits: SessionLimits | None,
        session_id: str | None,
        tentative_barge_in: bool = False,
        notifies_output_control: bool = False,
        client_output_bytes: int | None = None,
        output_wake: asyncio.Event | None = None,
        on_release: ReleaseObserver | None = None,
    ) -> SessionIdentity:
        self.outputs.wake = output_wake
        self.opened.append(request)
        return SessionIdentity(session_id or "call")

    def put(
        self,
        chunk: TimedChunk,
        modality: str,
        payload: ChunkPayload,
        *,
        output_format: str = VOICE_UNIT,
        eos: bool = False,
        kind: Literal["data", "input_done"] = "data",
    ) -> None:
        self.outputs.put_nowait(
            OutputChunk(
                CALL,
                0,
                chunk.seq,
                modality,
                chunk.t_start_ms,
                80.0,
                payload,
                output_format,
                eos=eos,
                kind=kind,
                turn=SESSION_REPLY_TURN,
            )
        )

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
        done: asyncio.Future[None] | None = None,
    ) -> int:
        self.appended.append(chunk)
        if chunk.payload:
            unit = {"text": f"w{chunk.seq} ", "pcm": b"\1\0" * SAMPLES_PER_FRAME}
        else:
            unit = {"text": "", "pcm": b""}
        if chunk.payload and not self.is_turn_open:
            self.is_turn_open = True
            self.put(
                chunk, CONTROL, {"type": TURN_STARTED}, output_format=SESSION_CONTROL
            )
        else:
            pass
        self.put(chunk, "audio", unit, eos=chunk.eos)
        if chunk.eos and self.is_turn_open:
            self.put(chunk, CONTROL, {"type": TURN_DONE}, output_format=SESSION_CONTROL)
        else:
            pass
        self.put(chunk, "audio", None, kind="input_done")
        if done is not None:
            asyncio.get_running_loop().call_soon(done.set_result, None)
        else:
            pass
        return chunk.seq

    def session_output_taker(self, session_identity: SessionIdentity):
        return queue_taker(self.outputs)

    async def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        while (chunk := await self.outputs.get()) is not None:
            yield chunk

    async def close_session(self, session_identity: SessionIdentity) -> None:
        self.outputs.put_nowait(None)


def test_a_call_over_the_websocket_streams_speech_and_its_transcript(model_dir):
    pipeline = ScriptedPipeline()
    client = Client(pipeline)
    app = create_app(
        client,
        model_name="personaplex",
        realtime_deployment=create_realtime_deployment(
            client, PersonaPlexSessionPipelineConfig(model_path=model_dir)
        ),
    )
    with TestClient(app).websocket_connect("/v1/realtime") as websocket:
        assert websocket.receive_json()["type"] == "session.created"
        websocket.send_json(
            {
                "event_id": "update",
                "type": "session.update",
                "session": {
                    "instructions": "Be brief.",
                    "sglang": {"voice": "NATM1", "sampling": {"seed": 7}},
                },
            }
        )
        events = [websocket.receive_json()]
        while events[-1]["type"] != "session.updated":
            events.append(websocket.receive_json())
        granted = events[-1]["session"]["sglang"]["granted"]
        for seq in range(2):
            websocket.send_json(
                {
                    "event_id": f"audio-{seq}",
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(b"\0" * UNIT_BYTES).decode("ascii"),
                    "sglang": {"seq": seq},
                }
            )
        websocket.send_json({"event_id": "end", "type": "sglang.input_audio.end"})
        events = [websocket.receive_json()]
        while events[-1]["type"] != "response.done":
            events.append(websocket.receive_json())

    assert granted["native_unit_ms"] == 80
    assert granted["output_modalities"] == ["audio"]
    assert pipeline.opened[0].params == {
        "seed": 7,
        "voice": "NATM1",
        "instructions": "Be brief.",
    }
    # Note (wilsonzheng0327): Input ending on a unit boundary is closed by an
    # empty end-of-input unit.
    assert [chunk.eos for chunk in pipeline.appended] == [False, False, True]
    assert pipeline.appended[-1].payload == b""
    types = [event["type"] for event in events]
    assert types.count("response.created") == 1
    assert types.count("response.output_audio.delta") == 2
    transcript = [
        event["delta"]
        for event in events
        if event["type"] == "response.output_audio_transcript.delta"
    ]
    assert "".join(transcript) == "w0 w1 "
    assert events[-1]["response"]["status"] == "completed"
