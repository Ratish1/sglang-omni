# SPDX-License-Identifier: Apache-2.0
"""A client that vanishes must not leave its realtime session behind."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.types import Message
from starlette.websockets import WebSocket

from sglang_omni.client.client import Client
from sglang_omni.config import RealtimeTranscriptionConfig
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.realtime import completion_turns
from sglang_omni.serve.realtime.completion_turns import build_completion_turn_deployment
from sglang_omni.serve.realtime.manager import RealtimeSessionManager
from sglang_omni.serve.realtime.task_cleanup import close_websocket
from sglang_omni.serve.realtime.types import RuntimeLimits
from tests.unit_test.fixtures.realtime_fakes import MODEL_NAME, HealthCoordinator

SESSION_UPDATE = json.dumps({"type": "session.update", "session": {}})
INVALID_JSON = "not json"


class FakeVAD:
    def __init__(self, config: object | None = None) -> None: ...

    def reset(self) -> None: ...


class IdleStrategy:
    def create_state(self, *, model_name: str, language: str | None) -> None:
        return None


class VanishingPeer:
    """ASGI peer whose socket fails the way uvicorn reports a closed connection."""

    def __init__(self, *, frames: list[str], failing_message_type: str) -> None:
        self.incoming: list[Message] = [
            {"type": "websocket.connect"},
            *({"type": "websocket.receive", "text": frame} for frame in frames),
        ]
        self.failing_message_type = failing_message_type
        self.sent_frame_count = 0

    async def receive(self) -> Message:
        if self.incoming:
            return self.incoming.pop(0)
        else:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    async def send(self, message: Message) -> None:
        if message["type"] == "websocket.send":
            self.sent_frame_count += 1
        else:
            pass
        # note (Qing Guo): The first frame reaches the client, so the failure is the reply to its last frame.
        if message["type"] == self.failing_message_type and (
            message["type"] != "websocket.send" or self.sent_frame_count > 1
        ):
            raise OSError("client vanished")
        else:
            pass


def websocket_scope(query_string: bytes = b"") -> dict[str, object]:
    return {
        "type": "websocket",
        "path": "/v1/realtime",
        "raw_path": b"/v1/realtime",
        "root_path": "",
        "scheme": "ws",
        "query_string": query_string,
        "headers": [],
        "subprotocols": [],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
        "asgi": {"version": "3.0"},
    }


def build_realtime_app() -> FastAPI:
    client = Client(HealthCoordinator(True))
    deployment = build_completion_turn_deployment(
        client,
        model_name=MODEL_NAME,
        supports_audio_output=False,
        smart_turn_model=None,
        limits=RuntimeLimits(),
    )
    return create_app(
        client,
        model_name=MODEL_NAME,
        enable_realtime=True,
        realtime_deployment=replace(deployment, max_connections=1),
        realtime_transcription=RealtimeTranscriptionConfig(strategy_cls=IdleStrategy),
    )


@pytest.fixture
def realtime_app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    monkeypatch.setattr(completion_turns, "StreamingVAD", FakeVAD)
    return build_realtime_app()


def test_a_transcription_is_not_bound_by_the_deployment_of_the_conversations(
    realtime_app: FastAPI,
) -> None:
    """Every pipeline has a deployment for conversations, whose model check and connection limit closed the transcription clients of an ASR server."""
    client = TestClient(realtime_app)
    transcription = "/v1/realtime?intent=transcription&model=openai/whisper-large-v3"
    with client.websocket_connect("/v1/realtime") as conversation:
        assert conversation.receive_json()["type"] == "session.created"
        with client.websocket_connect(transcription) as websocket:
            assert websocket.receive_json()["type"] != "error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query_string", "frame"),
    [(b"", SESSION_UPDATE), (b"intent=transcription", INVALID_JSON)],
    ids=["conversation", "transcription"],
)
async def test_client_vanishing_during_a_send_releases_its_session(
    realtime_app: FastAPI, query_string: bytes, frame: str
) -> None:
    peer = VanishingPeer(frames=[frame], failing_message_type="websocket.send")

    await realtime_app(websocket_scope(query_string), peer.receive, peer.send)

    assert peer.sent_frame_count == 2
    assert not realtime_app.state.realtime_manager.sessions


@pytest.mark.asyncio
async def test_close_websocket_tolerates_a_client_vanishing_mid_close() -> None:
    peer = VanishingPeer(frames=[], failing_message_type="websocket.close")
    websocket = WebSocket(websocket_scope(), peer.receive, peer.send)
    await websocket.accept()

    await close_websocket(websocket)


@pytest.mark.asyncio
async def test_manager_forgets_a_session_whose_teardown_failed() -> None:
    class FailingSession:
        async def teardown(self) -> None:
            raise RuntimeError("teardown failed")

    manager = RealtimeSessionManager(
        client=Client(HealthCoordinator(True)), model_name=MODEL_NAME
    )
    manager.sessions["session"] = FailingSession()

    with pytest.raises(RuntimeError, match="teardown failed"):
        await manager.close("session")

    assert not manager.sessions
