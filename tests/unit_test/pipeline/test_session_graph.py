# SPDX-License-Identifier: Apache-2.0
"""Session graphs: node routes joined by format-typed edges inside the coordinator."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import math
import random
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from multiprocessing.queues import Queue
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from sglang_omni.admission import QueueFullError
from sglang_omni.client import Client
from sglang_omni.config.schema import SessionControlEdgeConfig
from sglang_omni.models.streaming_cascade.base import (
    messages_chunk,
    text_chunk,
    transcript_chunk,
)
from sglang_omni.models.streaming_cascade.config import StreamingCascadePipelineConfig
from sglang_omni.models.streaming_cascade.recognizers import UtteranceRecognizer
from sglang_omni.pipeline import sessions as sessions_module
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.session_delivery import MIN_SLICE_MS, DeliveryPacer
from sglang_omni.pipeline.session_graph import SessionGraphRunner
from sglang_omni.pipeline.sessions import (
    CoordinatorSessions,
    NodeInbox,
    Session,
    SessionGraphRuntime,
    output_chunk,
    route_graph,
)
from sglang_omni.pipeline.types import SessionOutputBudgetError
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.messages import CompleteMessage, SubmitMessage
from sglang_omni.proto.session import (
    GRAPH_INPUT,
    TENTATIVE_BARGE_IN_METADATA_KEY,
    ControlEdge,
    DataEdge,
    OutputChunk,
    SessionGraph,
    SessionIdentity,
    SessionLimits,
    SessionNode,
    TentativeBargeInSources,
    TentativeBargeInSourcesResolver,
    TimedChunk,
    join_fragments,
    wire_size,
)
from sglang_omni.proto.streams import (
    AUDIO,
    COMMIT,
    CONFIGURE,
    CONTROL,
    IMAGE,
    IMAGE_FRAME,
    INTERRUPT,
    MESSAGES,
    PCM16,
    REPLY_DELIVERED,
    REPLY_PROGRESS,
    REPLY_RETIRED,
    REPLY_SENTENCE,
    RESUME_OUTPUT,
    SESSION_CONTROL,
    SPEECH_ID,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TENTATIVE_BARGE_IN_GROUP_COMPLETE,
    TENTATIVE_BARGE_IN_GROUP_ID,
    TENTATIVE_BARGE_IN_INTERNAL_FIELDS,
    TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID,
    TENTATIVE_BARGE_IN_REPLY_TURN,
    TENTATIVE_BARGE_IN_SPEECH_IDS,
    TEXT_DELTA,
    TRANSCRIPT_FORMAT,
    TURN_DONE,
    TURN_EMPTY,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    YIELD_OUTPUT,
    control_type,
)
from sglang_omni.scheduling.session import (
    ChunkEmitter,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.sglive.playback import Playback
from sglang_omni.sglive.recovery import TentativeBargeInPolicy
from tests.unit_test.fixtures.cascade_fakes import build, drain
from tests.unit_test.fixtures.pipeline_fakes import RecordingCoordinatorControlPlane
from tests.unit_test.fixtures.session_outputs import control_chunk
from tests.unit_test.fixtures.session_pipeline import (
    VAD_FACTORY,
    StageEvent,
    chunk,
    event_log,
    pipeline,
    wait_until,
)

NODES = ["left", "right"]
OUTPUT_TIMEOUT_S = 5
# How long after its append the upstream node emits in the hop test.
HOP_EMIT_AFTER_S = 0.1


def chain_graph() -> SessionGraph:
    return SessionGraph(
        nodes={
            "left": SessionNode(stages=("left",), inputs=("input",)),
            "right": SessionNode(stages=("right",), inputs=("left:text",)),
        },
        publish={"right": ("text",)},
    )


async def collect(outputs, count: int) -> list[OutputChunk]:
    return [
        await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S) for _ in range(count)
    ]


def test_graph_declaration_names_its_sources_and_readers():
    graph = chain_graph()
    assert graph.input_nodes() == ("left",)
    assert graph.reading_nodes("left", "text") == ("right",)
    assert graph.reading_nodes("left", "audio") == ()
    assert graph.reading_nodes("input", None) == ("left",)
    assert graph.is_published("right", "text") and not graph.is_published(
        "left", "text"
    )
    graph = control_graph()
    assert graph.control_targets("left", "interrupt") == (
        ("right", ControlEdge("left", "interrupt", should_preempt=True)),
    )
    assert graph.control_targets("input", "interrupt") == (
        ("right", ControlEdge("input", "interrupt")),
    )
    assert graph.control_targets("left", "turn.done") == ()
    assert graph.reading_nodes("left", "session") == ()


def voicechat_tool(
    *responses: str | DataEdge, controls: tuple[ControlEdge, ...] = ()
) -> dict[str, SessionNode]:
    """A chat node and the tool node it calls, answered on responses or controls."""
    return {
        "voicechat": SessionNode(
            ("voicechat",), ("input", *responses), controls=controls
        ),
        "tool": SessionNode(("tool",), ("voicechat:tool_call",)),
    }


def after_a(
    *inputs: str | DataEdge, controls: tuple[ControlEdge, ...] = ()
) -> dict[str, SessionNode]:
    return {
        "a": SessionNode(("a",), ("input",)),
        "b": SessionNode(("b",), inputs, controls=controls),
    }


def test_a_marked_feedback_edge_or_a_control_edge_closes_a_cycle_without_ordering_it():
    feedback = DataEdge("tool:tool_response", overflow="drop_oldest", feedback=True)
    assert SessionGraph(voicechat_tool(feedback), {}).order() == ("voicechat", "tool")
    controlled = voicechat_tool(controls=(ControlEdge("tool", "tool_response"),))
    assert SessionGraph(controlled, {}).order() == ("voicechat", "tool")


@pytest.mark.parametrize(
    ("nodes", "publish", "message"),
    [
        ({"a": SessionNode(("x",), ("b",))}, {}, "unknown inputs"),
        (
            {"a": SessionNode(("x",), ("b",)), "b": SessionNode(("y",), ("a",))},
            {},
            "no node reads",
        ),
        ({"a": SessionNode(("x",), ("input",))}, {"b": ("text",)}, "publish"),
        (after_a(controls=(ControlEdge("c", "interrupt"),)), {}, "unknown inputs"),
        (
            after_a(
                "input", DataEdge("a:text", capacity=2), DataEdge("a:audio", capacity=3)
            ),
            {},
            "bounds its edge from 'a' twice",
        ),
        (after_a("input", DataEdge("a", capacity=0)), {}, "capacity of at least 1"),
        (voicechat_tool("tool:tool_response"), {}, "cycle"),
        (
            voicechat_tool(DataEdge("tool:tool_response", feedback=True)),
            {},
            "must not block",
        ),
    ],
)
def test_graph_rejects_a_miswired_declaration(nodes, publish, message):
    with pytest.raises(ValueError, match=message):
        SessionGraph(nodes, publish)


def control_graph() -> SessionGraph:
    return SessionGraph(
        nodes={
            "left": SessionNode(stages=("left",), inputs=("input",)),
            "right": SessionNode(
                stages=("right",),
                inputs=(),
                controls=(
                    ControlEdge("left", "interrupt", should_preempt=True),
                    ControlEdge("input", "interrupt"),
                ),
            ),
        },
        publish={"left": ("session",)},
    )


@pytest.mark.asyncio
async def test_a_control_edge_delivers_the_event_as_a_control_operation(tmp_path):
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = control_graph()
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_control": "interrupt"})
        )
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, chunk(0))
        received = await collect(outputs, 1)
        assert [item.kind for item in received] == ["input_done"]
        await wait_until(
            lambda: ("control", "right", f"{identity.id}:right", "interrupt")
            in event_log(events)
        )
        event = TimedChunk("control", 0, 0, 0, {"type": "interrupt"}, "session")
        await coordinator.control_session(identity, event)
        await wait_until(
            lambda: ("control", "right", f"{identity.id}:right", "interrupt")
            in event_log(events)
        )
        with pytest.raises(ValueError, match="control edges"):
            await coordinator.control_session(identity, event, stages=["right"])
        with pytest.raises(ValueError, match="no node takes"):
            await coordinator.control_session(
                identity, TimedChunk("control", 0, 0, 0, {"type": "nudge"}, "session")
            )
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)


def test_a_pipeline_declares_its_session_as_one_route_or_one_graph():
    with pytest.raises(ValueError, match="session_route or session_graph"):
        Coordinator(
            "ipc://done",
            "ipc://abort",
            "left",
            session_route=lambda: NODES,
            session_graph=chain_graph(),
        )


@pytest.mark.asyncio
async def test_edge_chunks_reach_their_reader_and_only_published_data_reaches_the_client(
    tmp_path,
):
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = chain_graph()
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_format": "text"})
        )
        outputs = coordinator.session_outputs(identity)
        for seq in range(3):
            await coordinator.append_session(identity, chunk(seq))
        received = await collect(outputs, 6)
        receipts = [item for item in received if item.kind == "input_done"]
        data = [item for item in received if item.kind == "data"]
        assert [item.input_seq for item in receipts] == [0, 1, 2]
        assert [item.seq for item in received] == list(range(6))
        assert all(item.session_identity == identity for item in received)
        assert [item.payload["stage"] for item in data] == ["right"] * 3
        assert [item.payload["input"]["count"] for item in data] == [1, 2, 3]
        assert [item.payload["input"]["stage"] for item in data] == ["left"] * 3
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)
        closes = [event[1] for event in event_log(events) if event[0] == "close"]
        assert closes == ["right", "left"]


def test_a_notice_leaves_before_every_output_the_client_has_not_taken():
    playback = Playback(limits=SessionLimits(), notifies_output_control=True)
    playback.unpaced.append(QUEUED_INPUT_DONE)
    for command in (YIELD_OUTPUT, RESUME_OUTPUT):
        playback.send_output_control(
            OutputChunk(
                SessionIdentity("graph", 1),
                0,
                0,
                CONTROL,
                0,
                0,
                {"type": command},
                SESSION_CONTROL,
                turn=1,
            )
        )
    assert [control_type(playback.take(0.0)[0]) for _ in range(2)] == [
        YIELD_OUTPUT,
        RESUME_OUTPUT,
    ]
    assert playback.take(0.0) == QUEUED_INPUT_DONE
    Playback(limits=SessionLimits()).send_output_control(QUEUED_INPUT_DONE[0])
    assert Playback(limits=SessionLimits()).take(0.0) is None


def test_graph_outputs_count_against_max_output_bytes_until_the_client_takes_them():
    output = OutputChunk(
        SessionIdentity("graph", 1), 0, 0, "text", 0, 0, bytes(400), "text"
    )
    size = wire_size(output.to_dict())
    graph = SessionGraphRuntime(
        session_identity=SessionIdentity("graph", 1),
        graph=chain_graph(),
        nodes={},
        limits=SessionLimits(max_output_bytes=size * 2 - 1),
        playback=Playback(limits=SessionLimits(max_output_bytes=size * 2 - 1)),
    )
    sessions = SessionGraphRunner()
    graph.playback.reserve_graph_output("right", size)
    assert graph.playback.output_bytes == size
    with pytest.raises(
        SessionOutputBudgetError, match="node 'right' exceeds max_output_bytes"
    ):
        graph.playback.reserve_graph_output("right", size)


@pytest.mark.asyncio
async def test_input_fans_out_to_every_reader_and_input_done_waits_for_all(tmp_path):
    graph = SessionGraph(
        nodes={name: SessionNode(stages=(name,), inputs=("input",)) for name in NODES},
        publish={name: ("text",) for name in NODES},
    )
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = graph
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_format": "text"})
        )
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, chunk(0))
        received = await collect(outputs, 3)
        assert sorted(item.kind for item in received) == ["data", "data", "input_done"]
        assert {item.payload["stage"] for item in received if item.kind == "data"} == {
            "left",
            "right",
        }
        appends = [event for event in event_log(events) if event[0] == "append"]
        assert sorted(event[1] for event in appends) == NODES
        with pytest.raises(ValueError, match="contiguous"):
            await coordinator.append_session(identity, chunk(5))
        await coordinator.close_session(identity)
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)
        with pytest.raises(StopAsyncIteration):
            await anext(outputs)


@pytest.mark.asyncio
async def test_camera_frames_reach_only_the_nodes_that_read_them(tmp_path):
    names = ["vad", "seeing", "cascade"]
    graph = SessionGraph(
        nodes={
            "vad": SessionNode(
                stages=("vad",), inputs=("input:pcm16", "input:session")
            ),
            "seeing": SessionNode(
                stages=("seeing",), inputs=("input:pcm16", "input:image_frame")
            ),
            "cascade": SessionNode(stages=("cascade",), inputs=("input:pcm16",)),
        },
        publish={},
    )
    assert graph.reading_nodes("input", IMAGE_FRAME) == ("seeing",)
    async with pipeline(tmp_path, names=names) as (coordinator, events, _):
        coordinator.session_graph = graph
        identity = await coordinator.open_session(OmniRequest(None, {}))
        outputs = coordinator.session_outputs(identity)
        frame = TimedChunk(IMAGE, 0, 0, 0, b"\xff\xd8frame", format=IMAGE_FRAME)
        audio = TimedChunk(AUDIO, 0, 20, 1, b"pcm", format=PCM16)
        await coordinator.append_session(identity, frame)
        await coordinator.append_session(identity, audio)
        received = await collect(outputs, 2)
        assert [(item.kind, item.input_seq) for item in received] == [
            ("input_done", 0),
            ("input_done", 1),
        ]
        appends = [event for event in event_log(events) if event[0] == "append"]
        assert sorted(event[1] for event in appends) == [
            "cascade",
            "seeing",
            "seeing",
            "vad",
        ]
        await coordinator.close_session(identity)


@pytest.mark.asyncio
async def test_failed_node_open_closes_the_nodes_already_open(tmp_path):
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = chain_graph()
        with pytest.raises(RuntimeError, match="open failed"):
            await coordinator.open_session(OmniRequest(None, {"fail_open": "right"}))
        await wait_until(lambda: not coordinator.sessions)
        assert not coordinator.graphs
        log = event_log(events)
        opened = [event[1] for event in log if event[0] == "open"]
        closed = [event[1] for event in log if event[0] == "close"]
        assert "left" not in opened or "left" in closed


@pytest.mark.asyncio
async def test_a_node_that_ends_fails_the_graph_to_its_reader(tmp_path):
    async with pipeline(tmp_path, names=NODES) as (coordinator, _, _):
        coordinator.session_graph = chain_graph()
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_format": "text"})
        )
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, chunk(0))
        await collect(outputs, 2)
        await coordinator.close_node(coordinator.graphs[identity.id].nodes["right"])
        with pytest.raises(RuntimeError, match="session ended"):
            await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S)
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)


@pytest.mark.asyncio
async def test_open_without_a_route_follows_the_pipeline_route(tmp_path):
    async with pipeline(tmp_path) as (coordinator, events, _):
        identity = await coordinator.open_session(OmniRequest(None))
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, chunk(0))
        received = await collect(outputs, 2)
        assert {item.kind for item in received} == {"data", "input_done"}
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions)
        assert [event[1] for event in event_log(events) if event[0] == "open"] == [
            "source",
            "sink",
        ]
    async with pipeline(tmp_path, names=NODES) as (coordinator, _, _):
        with pytest.raises(ValueError, match="declares no Session"):
            await coordinator.open_session(OmniRequest(None))


def vad_graph() -> SessionGraph:
    return SessionGraph(
        nodes={
            "vad": SessionNode(stages=("vad",), inputs=("input",)),
            "right": SessionNode(stages=("right",), inputs=("input", "vad:session")),
        },
        publish={"vad": ("session",)},
    )


def audio(seq: int, payload: bytes, eos: bool = False) -> TimedChunk:
    return TimedChunk("audio", seq * 100, 100, seq, payload, "pcm16", eos=eos)


@pytest.mark.asyncio
async def test_the_vad_node_publishes_speech_boundaries_that_its_readers_also_take(
    tmp_path,
):
    async with pipeline(
        tmp_path, names=["vad", "right"], factories={"vad": VAD_FACTORY}
    ) as (coordinator, events, _):
        coordinator.session_graph = vad_graph()
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_every": 1000})
        )
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, audio(0, bytes(3200)))
        await coordinator.append_session(identity, audio(1, b"\x00\x10" * 1600))
        await coordinator.append_session(identity, audio(2, bytes(3200)))
        received = await collect(outputs, 5)
        boundaries = [
            (item.payload["type"], item.payload["t_ms"], item.t_start_ms)
            for item in received
            if item.kind == "data"
        ]
        assert boundaries == [
            ("speech.started", 100, 100),
            ("speech.stopped", 200, 200),
        ]
        assert [item.input_seq for item in received if item.kind == "input_done"] == [
            0,
            1,
            2,
        ]
        appended: list[int] = []

        def right_took_every_chunk() -> bool:
            appended.extend(
                e[3] for e in event_log(events) if e[:2] == ("append", "right")
            )
            return len(appended) >= 5

        await wait_until(right_took_every_chunk)
        assert sorted(appended) == [0, 1, 2, 3, 4]
        await coordinator.close_session(identity)


def hop_graph() -> SessionGraph:
    return SessionGraph(
        nodes={
            "left": SessionNode(stages=("left",), inputs=("input",)),
            "right": SessionNode(stages=("right",), inputs=("input", "left:session")),
        },
        publish={"left": ("session",)},
    )


@pytest.mark.asyncio
async def test_a_chunk_emitted_between_appends_reaches_the_reader_before_the_next_unit(
    tmp_path,
):
    """A node-to-node hop is not quantized to the client's appends: what a node emits after its append completes is forwarded at once."""
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = hop_graph()
        identity = await coordinator.open_session(
            OmniRequest(
                None,
                {"emit_control": "speech.stopped", "emit_after": HOP_EMIT_AFTER_S},
            )
        )
        outputs = coordinator.session_outputs(identity)
        log: list = []

        def right_appends() -> list[int]:
            log.extend(event_log(events))
            return [
                e[3]
                for e in log
                if e[:3] == ("append", "right", f"{identity.id}:right")
            ]

        await coordinator.append_session(identity, chunk(0))
        await wait_until(lambda: 1 in right_appends())
        received = await collect(outputs, 2)
        assert [(item.kind, item.input_seq) for item in received] == [
            ("input_done", 0),
            ("data", 0),
        ]
        assert received[1].payload == {"type": "speech.stopped"}
        await coordinator.append_session(identity, chunk(1))
        await wait_until(lambda: 2 in right_appends())
        assert right_appends() == [0, 1, 2]
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)


@pytest.mark.asyncio
async def test_a_node_merges_the_clocks_of_its_sources(tmp_path):
    """A control from another node may lie before the client's last control; only the client's own input keeps one timeline."""
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = SessionGraph(
            hop_graph().nodes, {"right": ("text",)}
        )
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_control": "speech.started"})
        )
        outputs = coordinator.session_outputs(identity)
        late = TimedChunk("control", 5000, 0, 0, {"type": "configure"}, "session")
        await coordinator.append_session(identity, late)
        await coordinator.append_session(identity, chunk(1))
        received = await collect(outputs, 2)
        assert [item.kind for item in received] == ["input_done", "input_done"]
        await wait_until(
            lambda: ("append", "right", f"{identity.id}:right", 3) in event_log(events)
        )
        with pytest.raises(ValueError, match="moves backwards"):
            await coordinator.append_session(
                identity,
                TimedChunk("control", 10, 0, 2, {"type": "configure"}, "session"),
            )
        await coordinator.close_session(identity)


@pytest.mark.asyncio
async def test_a_node_control_reaches_its_readers_but_never_the_client(tmp_path):
    async with pipeline(tmp_path, names=NODES) as (coordinator, events, _):
        coordinator.session_graph = SessionGraph(
            nodes={
                "left": SessionNode(stages=("left",), inputs=("input",)),
                "right": SessionNode(stages=("right",), inputs=("left:session",)),
            },
            publish={"left": ("session",)},
        )
        identity = await coordinator.open_session(
            OmniRequest(None, {"emit_control": "reply.progress"})
        )
        outputs = coordinator.session_outputs(identity)
        await coordinator.append_session(identity, chunk(0))
        received = await collect(outputs, 1)
        assert [item.kind for item in received] == ["input_done"]
        await wait_until(
            lambda: ("append", "right", f"{identity.id}:right", 0) in event_log(events)
        )
        await coordinator.close_session(identity)
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)


class NodeOutputsRunner(SessionGraphRunner):
    """Graph routing over one node whose outputs are given; node controls are recorded."""

    def __init__(
        self,
        node_outputs: list[OutputChunk],
        tentative_barge_in_sources_resolver: (
            TentativeBargeInSourcesResolver | None
        ) = None,
    ) -> None:
        super().__init__(
            tentative_barge_in_sources_resolver=tentative_barge_in_sources_resolver
        )
        self.node_outputs = node_outputs
        self.controls: list[TimedChunk] = []
        self.control_calls: list[
            tuple[SessionIdentity, TimedChunk, bool, bool, tuple[str, ...]]
        ] = []

    async def take_node_outputs(self, session):
        for output in self.node_outputs:
            yield output

    async def control_node(
        self,
        session,
        event,
        *,
        stages=None,
        should_preempt=False,
        is_ordered=True,
        preempted_request_ids=(),
    ):
        self.controls.append(event)
        self.control_calls.append(
            (
                session.session_identity,
                event,
                should_preempt,
                is_ordered,
                preempted_request_ids,
            )
        )


def node_sessions(
    names, open_index: int = 0, limits: SessionLimits | None = None
) -> dict[str, Session]:
    """The nodes of a hand-built graph named graph, one stage each."""
    return {
        name: Session(
            session_identity=SessionIdentity(f"graph:{name}", open_index),
            request=OmniRequest(None),
            stages=(name,),
            bindings={},
            limits=limits or SessionLimits(),
        )
        for name in names
    }


def register_nodes(
    runner: CoordinatorSessions, graph: SessionGraphRuntime, *names: str
) -> None:
    """Register the named nodes of a hand-built graph, or all of them, as open sessions of the runner."""
    for name in names or tuple(graph.nodes):
        runner.sessions[graph.nodes[name].session_identity.id] = graph.nodes[name]


def reply_runtime(sessions: SessionGraphRunner) -> SessionGraphRuntime:
    """A graph of one reply node interrupted by the client, with its node session registered."""
    runtime = SessionGraphRuntime(
        session_identity=SessionIdentity("graph"),
        graph=SessionGraph(
            nodes={
                "reply": SessionNode(
                    ("reply",),
                    ("input",),
                    controls=(ControlEdge("input", "interrupt"),),
                )
            },
            publish={"reply": ("text_delta", "session")},
        ),
        nodes=node_sessions(("reply",)),
        limits=SessionLimits(),
        playback=Playback(limits=SessionLimits()),
        client_sequences={"reply": {}},
    )
    register_nodes(sessions, runtime)
    return runtime


def reply_output(output_format: str, payload: dict, turn: int) -> OutputChunk:
    modality = "control" if output_format == "session" else "text"
    return OutputChunk(
        SessionIdentity("graph:reply"),
        0,
        0,
        modality,
        0,
        0,
        payload,
        output_format,
        turn=turn,
    )


@pytest.mark.asyncio
async def test_an_interrupted_node_publishes_only_the_end_of_the_interrupted_turn():
    sessions = NodeOutputsRunner(
        [
            reply_output("text_delta", {"text": "stale"}, 1),
            reply_output("session", {"type": "turn.done"}, 1),
            reply_output("session", {"type": "turn.interrupted"}, 1),
            reply_output("text_delta", {"text": "next"}, 2),
        ]
    )
    graph = reply_runtime(sessions)
    interrupt = TimedChunk("control", 0, 0, 0, {"type": "interrupt"}, "session", turn=1)
    await sessions.control_graph(graph, interrupt, None, False)
    assert sessions.controls == [interrupt]
    await sessions.route_graph_outputs(graph, "reply")
    published = []
    while (item := graph.playback.take(asyncio.get_running_loop().time())) is not None:
        published.append(item[0])
    assert [(item.payload, item.turn) for item in published] == [
        ({"type": "turn.interrupted"}, 1),
        ({"text": "next"}, 2),
    ]


def text_output(text: str) -> TimedChunk:
    return TimedChunk("text", 0, 0, 0, {"text": text}, "text")


class RouteRunner(SessionGraphRunner):
    """A route without its stages: a test emits what they would send. Given early_output, the stage sends it before the open has returned."""

    def __init__(self, early_output: TimedChunk | None = None) -> None:
        super().__init__()
        self.early_output = early_output
        self.replica_topology = SimpleNamespace(logical_name=lambda owner: owner)

    async def open_route(
        self, request, *, stages, limits, session_id, begins_at_entry_stage
    ) -> SessionIdentity:
        session = Session(
            session_identity=SessionIdentity(session_id),
            request=request,
            stages=tuple(stages),
            bindings={},
            limits=limits,
        )
        self.sessions[session_id] = session
        if self.early_output is not None:
            self.emit(session, self.early_output)
        else:
            pass
        return session.session_identity

    async def submit_request(self, *args: object, **kwargs: object) -> None:
        pass

    def begin_graph_close(self, graph: SessionGraphRuntime) -> None:
        graph.is_closing = True

    def emit(self, session: Session, chunk: TimedChunk) -> None:
        self.emit_session_output(session, "read", 0, chunk)


async def open_test_route(
    runner: RouteRunner, limits: SessionLimits | None = None
) -> tuple[SessionGraphRuntime, Session]:
    await runner.open_graph(
        OmniRequest(None), graph=route_graph(["reply"]), limits=limits, session_id="s"
    )
    graph = runner.graphs["s"]
    return graph, graph.nodes["route"]


@pytest.mark.asyncio
async def test_what_a_route_s_stage_sends_before_its_open_returned_reaches_the_client():
    runner = RouteRunner(early_output=text_output("hello"))
    graph, session = await open_test_route(runner)
    assert runner.take_graph_output(graph).payload == {"text": "hello"}
    assert runner.take_graph_output(graph) is None
    assert graph.playback.output_bytes == session.output_bytes == 0


@pytest.mark.asyncio
async def test_a_route_counts_what_its_stage_sent_since_the_reader_last_emptied_it():
    """Every single output the reader took started the count again, so a slow reader never met the limit."""
    runner = RouteRunner()
    graph, session = await open_test_route(runner, SessionLimits(max_output_chunks=2))
    for text in ("one", "two"):
        runner.emit(session, text_output(text))
    assert runner.take_graph_output(graph).payload == {"text": "one"}
    runner.emit(session, text_output("three"))
    assert runner.take_graph_output(graph).payload == {"text": "two"}
    runner.emit(session, text_output("four"))
    with pytest.raises(SessionOutputBudgetError, match="session output budget"):
        runner.emit(session, text_output("five"))
    assert runner.take_graph_output(graph).payload == {"text": "three"}
    runner.emit(session, text_output("six"))


@pytest.mark.asyncio
async def test_a_route_that_closes_gives_its_client_no_more_output():
    """A client that was behind still got what was due while its session closed."""
    runner = RouteRunner()
    graph, session = await open_test_route(runner)
    for text in ("one", "two"):
        runner.emit(session, text_output(text))
    assert runner.take_graph_output(graph).payload == {"text": "one"}
    runner.begin_session_close(session)
    assert runner.take_graph_output(graph) is None
    assert graph.is_closing and graph.playback.output_bytes == 0


@pytest.mark.asyncio
async def test_what_a_stage_sends_by_itself_belongs_to_the_latest_input_the_route_took():
    """It named the last input the stage had been given, so a reply's end fell to a unit before those that waited."""
    runner = RouteRunner()
    graph, session = await open_test_route(runner)
    read_request = await runner.submit_session_operation(session, "read")
    for seq in range(3):
        runner.append_graph(graph, TimedChunk(AUDIO, seq * 20, 20, seq, b"pcm"))
    read_output = SimpleNamespace(chunk=text_output("by itself").to_dict())
    runner.session_stream_handlers[read_request](read_output)
    assert runner.take_graph_output(graph).input_seq == 2


@pytest.mark.asyncio
async def test_a_route_refuses_an_input_larger_than_all_it_may_hold():
    runner = RouteRunner()
    limits = SessionLimits(max_chunk_bytes=4096, max_pending_bytes=1024)
    graph, _ = await open_test_route(runner, limits)
    with pytest.raises(QueueFullError):
        runner.append_graph(graph, TimedChunk(AUDIO, 0, 20, 0, bytes(2048)))
    assert runner.append_graph(graph, TimedChunk(AUDIO, 0, 20, 0, bytes(512))) == 0


@pytest.mark.asyncio
async def test_a_route_gives_its_client_every_control_its_stage_sends():
    """The client of a graph hears no control between nodes; a route has one node, and its client lost them too."""
    runner = RouteRunner()
    graph, session = await open_test_route(runner)
    runner.emit(session, control_chunk(REPLY_SENTENCE, turn=1))
    assert control_type(runner.take_graph_output(graph)) == REPLY_SENTENCE


def bounded_reader_runtime(sessions: SessionGraphRunner) -> SessionGraphRuntime:
    """A reply node whose text_delta a reader takes over an edge holding one chunk, and then an observer the interrupt does not reach; the client's interrupt reaches the reply and the reader, and no forwarder drains either reader."""
    interrupt = ControlEdge("input", "interrupt")
    nodes = {
        "reply": SessionNode(("reply",), ("input",), controls=(interrupt,)),
        "reader": SessionNode(
            ("reader",),
            (DataEdge("reply:text_delta", capacity=1),),
            controls=(interrupt,),
        ),
        "observer": SessionNode(
            ("observer",), (DataEdge("reply:text_delta", capacity=2),)
        ),
    }
    runtime = SessionGraphRuntime(
        session_identity=SessionIdentity("graph"),
        graph=SessionGraph(nodes=nodes, publish={"reply": ("text_delta", "session")}),
        nodes=node_sessions(nodes, limits=SessionLimits(max_pending_chunks=0)),
        limits=SessionLimits(max_pending_chunks=0),
        playback=Playback(limits=SessionLimits()),
        client_sequences={name: {} for name in nodes},
    )
    register_nodes(sessions, runtime)
    return runtime


@pytest.mark.asyncio
async def test_a_producer_held_on_a_full_edge_drops_a_turn_interrupted_meanwhile():
    """A chunk that passed the fence and then waited for room on a reader's edge must reach neither the client nor the readers after that one once its turn was interrupted during the wait."""
    sessions = NodeOutputsRunner(
        [
            reply_output("text_delta", {"text": "first"}, 1),
            reply_output("text_delta", {"text": "second"}, 1),
            reply_output("session", {"type": "turn.interrupted"}, 1),
            reply_output("text_delta", {"text": "next"}, 2),
        ]
    )
    graph = bounded_reader_runtime(sessions)
    routing = asyncio.create_task(sessions.route_graph_outputs(graph, "reply"))
    await wait_until(lambda: len(graph.playback.unpaced) == 1)
    interrupt = TimedChunk("control", 0, 0, 0, {"type": "interrupt"}, "session", turn=1)
    await sessions.control_graph(graph, interrupt, None, False)
    await asyncio.wait_for(routing, OUTPUT_TIMEOUT_S)
    published = []
    while (item := graph.playback.take(asyncio.get_running_loop().time())) is not None:
        published.append(item[0])
    assert [(item.payload, item.turn) for item in published] == [
        ({"text": "first"}, 1),
        ({"type": "turn.interrupted"}, 1),
        ({"text": "next"}, 2),
    ]
    assert [
        (item.chunk.payload, item.chunk.turn)
        for item in graph.nodes["observer"].inbox.queued
    ] == [({"text": "first"}, 1), ({"text": "next"}, 2)]


@pytest.mark.asyncio
async def test_a_node_without_a_pacer_waits_while_the_client_has_max_output_chunks_to_take():
    sessions = NodeOutputsRunner(
        [
            reply_output("text_delta", {"text": "first"}, 1),
            reply_output("text_delta", {"text": "second"}, 1),
        ]
    )
    graph = reply_runtime(sessions)
    graph.playback.limits = SessionLimits(max_output_chunks=1)
    routing = asyncio.create_task(sessions.route_graph_outputs(graph, "reply"))
    await wait_until(lambda: len(graph.playback.unpaced) == 1)
    await asyncio.sleep(0)
    assert not routing.done()
    now = asyncio.get_running_loop().time()
    assert graph.playback.take(now)[0].payload == {"text": "first"}
    await asyncio.wait_for(routing, OUTPUT_TIMEOUT_S)
    assert [output.payload for output, _, _ in graph.playback.unpaced] == [
        {"text": "second"}
    ]


def two_edge_reader(
    limits: SessionLimits, overflow: str
) -> tuple[SessionGraphRunner, SessionGraphRuntime, NodeInbox]:
    """A reader whose pump is not started, with an edge of two chunks from writer and one of one chunk from other."""
    nodes = {
        "writer": SessionNode(("writer",), ("input",)),
        "other": SessionNode(("other",), ("input",)),
        "reader": SessionNode(
            ("reader",),
            (
                DataEdge("writer:text", capacity=2, overflow=overflow),
                DataEdge("other:text", capacity=1),
            ),
        ),
    }
    graph = SessionGraphRuntime(
        session_identity=SessionIdentity("graph"),
        graph=SessionGraph(nodes=nodes, publish={}),
        nodes=node_sessions(nodes, limits=limits),
        limits=limits,
        playback=Playback(limits=SessionLimits()),
        client_sequences={name: {} for name in nodes},
    )
    return SessionGraphRunner(), graph, graph.nodes["reader"].inbox


def reader_text(seq: int) -> TimedChunk:
    return TimedChunk("text", 0, 0, seq, {"text": str(seq)}, "text", turn=1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overflow", "queued"), [("block", [0, 1, 2]), ("drop_oldest", [0, 2, 3])]
)
async def test_the_edges_of_a_node_share_its_session_s_room_and_hold_their_own_bound_behind_it(
    overflow, queued
):
    """Every edge had the session's room to itself, so a node with two edges held more than its bounds, and a drop took a chunk the session had admitted."""
    runner, graph, inbox = two_edge_reader(
        SessionLimits(max_pending_chunks=1), overflow
    )
    for seq in range(3):
        await runner.put_graph_inbox(graph, "reader", "writer", reader_text(seq), 10)
    await runner.put_graph_inbox(graph, "reader", "other", reader_text(10), 10)
    fourth = asyncio.create_task(
        runner.put_graph_inbox(graph, "reader", "writer", reader_text(3), 10)
    )
    second_of_other = asyncio.create_task(
        runner.put_graph_inbox(graph, "reader", "other", reader_text(11), 10)
    )
    await asyncio.sleep(0)
    assert [
        item.chunk.seq for item in inbox.queued if item.source == "writer"
    ] == queued
    assert fourth.done() == (overflow == "drop_oldest") and not second_of_other.done()
    while inbox.queued:
        inbox.finish(inbox.take())
        await asyncio.sleep(0)
    assert fourth.done() and second_of_other.done()
    assert inbox.held_chunks == 0 and not any(inbox.waiting.values())


@pytest.mark.asyncio
async def test_a_node_s_input_is_recorded_as_admitted_when_its_session_admitted_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The record was made when the pump took the input, so the profile no longer showed how long an admitted input waited."""
    runner, graph, inbox = two_edge_reader(SessionLimits(), "block")
    recorded = []
    monkeypatch.setattr(
        sessions_module,
        "emit_session_unit_event",
        lambda **event: recorded.append(event["timestamp_ns"]),
    )
    before = time.time_ns()
    await runner.put_graph_inbox(graph, "reader", "writer", reader_text(0), 10)
    after = time.time_ns()
    await asyncio.sleep(0.002)
    list(runner.take_input(graph.nodes["reader"], inbox.take()))
    [admitted_at_ns] = recorded
    assert before <= admitted_at_ns <= after


@pytest.mark.asyncio
async def test_a_chunk_over_the_session_s_byte_bound_waits_on_its_edge():
    runner, graph, inbox = two_edge_reader(
        SessionLimits(max_pending_bytes=1000), "block"
    )
    for seq in range(2):
        await runner.put_graph_inbox(graph, "reader", "writer", reader_text(seq), 600)
    assert (inbox.admitted, inbox.held_bytes, inbox.waiting["writer"]) == (1, 600, 1)
    inbox.finish(inbox.take())
    assert (inbox.admitted, inbox.held_bytes, inbox.waiting["writer"]) == (1, 600, 0)


def timeline_runtime(
    sessions: SessionGraphRunner,
    publish: tuple[str, ...],
    plugin_streams: frozenset[tuple[str, str]],
) -> SessionGraphRuntime:
    """The reply graph with a shared timeline, publishing publish, after 600 ms of input."""
    graph = reply_runtime(sessions)
    graph.graph = replace(
        graph.graph,
        publish={"reply": publish},
        shared_timeline=True,
        plugin_streams=plugin_streams,
    )
    graph.modality_end_ms[AUDIO] = 600.0
    return graph


def media_output(
    modality: str, output_format: str, duration_ms: float, turn: int
) -> OutputChunk:
    return OutputChunk(
        SessionIdentity("graph:reply"),
        0,
        0,
        modality,
        0,
        duration_ms,
        b"media",
        output_format,
        turn=turn,
    )


def published_timeline(graph: SessionGraphRuntime) -> list[tuple[str, float]]:
    """(label, t_start_ms) of every output waiting for the client."""
    timeline = []
    while (item := graph.playback.take(asyncio.get_running_loop().time())) is not None:
        output = item[0]
        timeline.append((control_type(output) or output.format, output.t_start_ms))
    return timeline


def stamped_motion(t_start_ms: float, turn: int | None) -> OutputChunk:
    """An 800 ms block of a continuous motion stream its node stamps on the input timeline, with the reply turn it shows or none while it listens."""
    return OutputChunk(
        SessionIdentity("graph:reply"),
        0,
        0,
        "motion",
        t_start_ms,
        800,
        b"pose",
        "stamped_motion",
        turn=turn,
    )


@pytest.mark.asyncio
async def test_a_stream_on_the_input_timeline_keeps_its_stamps_and_moves_no_reply_clock():
    """A plugin stream keeps its node's input-timeline stamps, so a reply's start neither shifts it nor waits for it, and turn.done never waits for it."""

    def audio(turn: int) -> OutputChunk:
        return media_output(AUDIO, PCM16, 100, turn)

    sessions = NodeOutputsRunner(
        [
            stamped_motion(0.0, None),
            stamped_motion(800.0, None),
            reply_output("session", {"type": "turn.started"}, 1),
            audio(1),
            stamped_motion(1600.0, 1),
            audio(1),
            stamped_motion(2400.0, 1),
            reply_output("session", {"type": "turn.done"}, 1),
        ]
    )
    graph = timeline_runtime(
        sessions,
        (PCM16, "stamped_motion", "session"),
        frozenset({("reply", "stamped_motion")}),
    )
    graph.modality_end_ms[AUDIO] = 1000.0
    await sessions.route_graph_outputs(graph, "reply")
    assert published_timeline(graph) == [
        ("stamped_motion", 0.0),
        ("stamped_motion", 800.0),
        ("turn.started", 1000.0),
        (PCM16, 1000.0),
        ("stamped_motion", 1600.0),
        (PCM16, 1100.0),
        ("stamped_motion", 2400.0),
        ("turn.done", 1200.0),
    ]
    graph.modality_end_ms[AUDIO] = 2000.0
    sessions.node_outputs = [
        reply_output("session", {"type": "turn.started"}, 2),
        audio(2),
        stamped_motion(3200.0, 2),
    ]
    await sessions.route_graph_outputs(graph, "reply")
    assert published_timeline(graph) == [
        ("turn.started", 2000.0),
        (PCM16, 2000.0),
        ("stamped_motion", 3200.0),
    ]


@pytest.mark.asyncio
async def test_an_interrupt_drops_the_interrupted_turn_of_a_stream_on_the_input_timeline():
    sessions = NodeOutputsRunner(
        [
            stamped_motion(1600.0, 1),
            reply_output("session", {"type": "turn.interrupted"}, 1),
            stamped_motion(2400.0, None),
        ]
    )
    graph = timeline_runtime(
        sessions,
        ("stamped_motion", "session"),
        frozenset({("reply", "stamped_motion")}),
    )
    interrupt = TimedChunk("control", 0, 0, 0, {"type": "interrupt"}, "session", turn=1)
    await sessions.control_graph(graph, interrupt, None, False)
    await sessions.route_graph_outputs(graph, "reply")
    assert published_timeline(graph) == [
        ("turn.interrupted", 600.0),
        ("stamped_motion", 2400.0),
    ]


def report_runtime(sessions: SessionGraphRunner) -> SessionGraphRuntime:
    """A tts node whose session output the aligner reads, and a dialog that takes the aligner's progress on a control edge; both publish session."""
    nodes = {
        "tts": SessionNode(("tts",), ("input",)),
        "aligner": SessionNode(("aligner",), ("tts:session",)),
        "dialog": SessionNode(
            ("dialog",),
            ("input",),
            controls=(ControlEdge("aligner", "reply.progress"),),
        ),
    }
    runtime = SessionGraphRuntime(
        session_identity=SessionIdentity("graph"),
        graph=SessionGraph(
            nodes=nodes, publish={"tts": ("session",), "aligner": ("session",)}
        ),
        nodes=node_sessions(nodes),
        limits=SessionLimits(),
        playback=Playback(limits=SessionLimits()),
        client_sequences={name: {} for name in nodes},
    )
    register_nodes(sessions, runtime)
    return runtime


@pytest.mark.asyncio
async def test_a_report_reaches_the_client_only_from_a_node_no_node_reads():
    progress = {"type": "reply.progress", "text_end": 4, "audio_ms": 500.0}
    sessions = NodeOutputsRunner(
        [
            reply_output("session", progress, 1),
            reply_output("session", {"type": "turn.started"}, 1),
        ]
    )
    graph = report_runtime(sessions)
    await sessions.route_graph_outputs(graph, "tts")
    assert graph.playback.take(asyncio.get_running_loop().time())[0].payload == {
        "type": "turn.started"
    }
    assert graph.playback.take(asyncio.get_running_loop().time()) is None
    assert [item.chunk.payload for item in graph.nodes["aligner"].inbox.queued] == [
        progress,
        {"type": "turn.started"},
    ]
    sessions.node_outputs = [reply_output("session", progress, 1)]
    await sessions.route_graph_outputs(graph, "aligner")
    assert [event.payload for event in sessions.controls] == [progress]
    published = graph.playback.take(asyncio.get_running_loop().time())[0]
    assert (published.payload, published.turn) == (progress, 1)
    assert graph.playback.take(asyncio.get_running_loop().time()) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "control",
    [{"type": "reply.sentence", "language": "English"}, {"type": "reply.synthesized"}],
    ids=["sentence", "synthesized"],
)
async def test_what_the_synthesizer_tells_other_nodes_reaches_its_readers_but_never_the_client(
    control,
):
    """reply.sentence and reply.synthesized are only for the nodes that read the speech; as ordinary controls the client would get them as events the realtime API does not define."""
    sessions = NodeOutputsRunner(
        [
            reply_output("session", control, 1),
            reply_output("session", {"type": "turn.started"}, 1),
        ]
    )
    graph = report_runtime(sessions)
    await sessions.route_graph_outputs(graph, "tts")
    assert graph.playback.take(asyncio.get_running_loop().time())[0].payload == {
        "type": "turn.started"
    }
    assert graph.playback.take(asyncio.get_running_loop().time()) is None
    assert [item.chunk.payload for item in graph.nodes["aligner"].inbox.queued] == [
        control,
        {"type": "turn.started"},
    ]


def input_runtime(
    nodes: dict[str, SessionNode], limits: SessionLimits
) -> SessionGraphRuntime:
    """An open graph of nodes whose tasks are not started, so client input stays in their inboxes."""
    return SessionGraphRuntime(
        session_identity=SessionIdentity("graph"),
        graph=SessionGraph(nodes=nodes, publish={}),
        nodes=node_sessions(nodes, limits=limits),
        limits=limits,
        playback=Playback(limits=limits),
        client_sequences={name: {} for name in nodes},
    )


def test_a_graph_append_keeps_the_input_contract():
    sessions = SessionGraphRunner()
    graph = input_runtime(
        {"reply": SessionNode(("reply",), ("input",))},
        SessionLimits(max_chunk_bytes=256, max_modalities=2),
    )
    with pytest.raises(ValueError, match="max_chunk_bytes"):
        sessions.append_graph(graph, TimedChunk("audio", 0, 20, 0, bytes(512)))
    payload = {"text": "first"}
    sessions.append_graph(graph, TimedChunk("text", 0, 0, 0, payload, "text_delta"))
    payload["text"] = "edited"
    assert graph.nodes["reply"].inbox.queued[0].chunk.payload == {"text": "first"}
    sessions.append_graph(graph, TimedChunk("audio", 0, 20, 1, b"pcm", eos=True))
    with pytest.raises(ValueError, match="after EOS"):
        sessions.append_graph(graph, TimedChunk("audio", 20, 20, 2, b"pcm"))
    with pytest.raises(ValueError, match="after EOS"):
        sessions.append_graph(graph, TimedChunk("image", 0, 0, 2, b"png"))
    assert graph.next_input == 2


def test_an_input_starts_where_the_last_one_ended_whatever_the_rounding() -> None:
    sessions = SessionGraphRunner()
    graph = input_runtime(
        {"reply": SessionNode(("reply",), ("input",))}, SessionLimits()
    )
    start_ms, middle_ms, end_ms, overlap_ms = (
        samples * 1000 / 24000 for samples in (770, 2690, 4610, 4609)
    )
    assert middle_ms < start_ms + (middle_ms - start_ms)
    for seq, (from_ms, to_ms) in enumerate(
        ((start_ms, middle_ms), (middle_ms, end_ms))
    ):
        sessions.append_graph(
            graph, TimedChunk("audio", from_ms, to_ms - from_ms, seq, b"pcm")
        )
    with pytest.raises(ValueError, match="overlaps"):
        sessions.append_graph(graph, TimedChunk("audio", overlap_ms, 80, 2, b"pcm"))
    assert graph.next_input == 2


def test_the_client_eos_enters_a_node_behind_the_feedback_its_inbox_holds():
    sessions = SessionGraphRunner()
    graph = input_runtime(
        voicechat_tool(
            DataEdge("tool:tool_response", overflow="drop_oldest", feedback=True)
        ),
        SessionLimits(),
    )
    graph.open_turns.add(1)
    sessions.append_graph(graph, chunk(0, eos=True))
    inbox = graph.nodes["voicechat"].inbox
    assert not inbox.queued and graph.eos_waiting.keys() == {"voicechat"}
    inbox.put("tool", chunk(7), None, 0)
    graph.open_turns.discard(1)
    sessions.release_client_eos(graph)
    assert [item.source for item in inbox.queued] == ["tool", GRAPH_INPUT]
    assert inbox.queued[-1].chunk.eos and not graph.eos_waiting


def test_a_drop_oldest_append_that_cannot_confirm_the_dropped_input_changes_nothing():
    sessions = SessionGraphRunner()
    edge = DataEdge("input", capacity=1, overflow="drop_oldest")
    graph = input_runtime(
        {name: SessionNode((name,), (edge,)) for name in NODES},
        SessionLimits(max_output_chunks=1, max_pending_chunks=0),
    )
    sessions.append_graph(graph, chunk(0))
    graph.playback.unpaced.append(QUEUED_INPUT_DONE)
    with pytest.raises(QueueFullError):
        sessions.append_graph(graph, chunk(1))
    assert graph.next_input == 1
    assert graph.pending_input_done == {0: 2}
    assert [
        [item.client_sequence for item in graph.nodes[name].inbox.queued]
        for name in NODES
    ] == [
        [0],
        [0],
    ]
    graph.playback.take(0.0)
    assert sessions.append_graph(graph, chunk(1)) == 1
    confirmed = graph.playback.take(0.0)[0]
    assert (confirmed.kind, confirmed.input_seq) == ("input_done", 0)
    assert graph.pending_input_done == {1: 2}


def test_an_input_confirmation_that_finds_the_output_queue_full_exhausts_the_output_budget():
    sessions = SessionGraphRunner()
    graph = input_runtime(
        {name: SessionNode((name,), ("input",)) for name in NODES},
        SessionLimits(max_output_chunks=1),
    )
    graph.playback.unpaced.append(QUEUED_INPUT_DONE)
    with pytest.raises(SessionOutputBudgetError, match="confirmed input seq 0"):
        sessions.emit_graph_input_done(graph, "left", chunk(0))
    assert graph.next_output == 0


def test_control_edge_does_not_address_internal_stages():
    with pytest.raises(ValueError, match="target_stages"):
        SessionControlEdgeConfig(
            kind="control",
            source="tool",
            event="tool_response",
            target_stages=["perception"],
        )


@pytest.mark.asyncio
async def test_node_control_broadcast_and_late_tool_reply_fence(tmp_path):
    async with pipeline(tmp_path) as (coordinator, events, _):
        coordinator.session_graph = SessionGraph(
            {"model": SessionNode(("source", "sink"), ("input",))}, {}
        )
        identity = await coordinator.open_session(OmniRequest(None))
        graph = coordinator.graphs[identity.id]
        for event, turns in (("interrupt", (41, 42)), ("tool_response", (41, 42, 43))):
            for turn in turns:
                chunk = replace(
                    control_chunk(event, turn=turn),
                    format="session" if event == "interrupt" else event,
                )
                await coordinator.control_edge(
                    graph,
                    "model",
                    ControlEdge("input", event, should_preempt=True),
                    chunk,
                )
        controls = []

        def received_controls():
            controls.extend(
                event for event in event_log(events) if event[0] == "control"
            )
            return len(controls) == 6

        await wait_until(received_controls)
        assert [(event[1], event[3]) for event in controls] == [
            (stage, event)
            for event in ("interrupt", "interrupt", "tool_response")
            for stage in ("source", "sink")
        ]
        await coordinator.close_session(identity)


@pytest.mark.asyncio
async def test_an_interrupt_drops_released_audio_still_waiting_for_the_client():
    identity = SessionIdentity("graph", 1)
    graph = SessionGraphRuntime(
        session_identity=identity,
        graph=SessionGraph(
            nodes={"speaker": SessionNode(stages=("speaker",), inputs=("input",))},
            publish={"speaker": ("pcm16",)},
        ),
        nodes=node_sessions(("speaker",), 1),
        limits=SessionLimits(max_output_chunks=1),
        playback=Playback(limits=SessionLimits(max_output_chunks=1)),
    )
    pacer = DeliveryPacer(250, graph.playback.output_wake)
    graph.playback.pacers["speaker"] = pacer

    def reply(kind: str | None, turn: int) -> OutputChunk:
        if kind is None:
            return OutputChunk(
                identity, 0, 0, "audio", 0, 100, bytes(3200), "pcm16", turn=turn
            )
        else:
            return OutputChunk(
                identity, 0, 0, "control", 0, 0, {"type": kind}, "session", turn=turn
            )

    filler = reply(None, 0)
    graph.playback.unpaced.append((filler, 0, "dialog"))
    pacer.offer(reply("turn.started", 1), 10)
    pacer.offer(reply(None, 1), 3300)
    graph.playback.output_bytes = 3310
    runner = SessionGraphRunner()
    outputs = runner.graph_outputs(graph)
    graph.interrupted_turns["speaker"] = {1}
    graph.playback.output_bytes -= pacer.purge(1)
    assert (await anext(outputs)).payload == filler.payload
    graph.playback.output_bytes += 3300
    pacer.offer(reply(None, 1), 3300)
    taken = asyncio.ensure_future(anext(outputs))
    await asyncio.sleep(0.05)
    assert not taken.done() and graph.playback.output_bytes == 0
    graph.playback.output_bytes += 10
    graph.playback.output_bytes -= pacer.offer(reply("turn.interrupted", 1), 10)
    delivered = await asyncio.wait_for(taken, OUTPUT_TIMEOUT_S)
    assert delivered.payload == {"type": "turn.interrupted"}
    assert graph.playback.take(asyncio.get_running_loop().time()) is None
    assert graph.playback.output_bytes == 0
    await outputs.aclose()


@pytest.mark.asyncio
async def test_an_interrupt_tells_the_paced_node_readers_the_audio_it_delivered():
    identity = SessionIdentity("graph", 1)
    graph = SessionGraphRuntime(
        session_identity=identity,
        graph=SessionGraph(
            nodes={
                "speaker": SessionNode(stages=("speaker",), inputs=("input",)),
                "listener": SessionNode(
                    stages=("listener",), inputs=("speaker:session",)
                ),
            },
            publish={"speaker": ("pcm16",)},
        ),
        nodes=node_sessions(("speaker", "listener"), 1),
        limits=SessionLimits(),
        playback=Playback(limits=SessionLimits()),
    )
    pacer = DeliveryPacer(250, asyncio.Event())
    graph.playback.pacers["speaker"] = pacer
    for turn, t_start_ms in ((1, 0), (2, 0), (2, 100)):
        pacer.offer(
            OutputChunk(
                identity,
                0,
                0,
                "audio",
                t_start_ms,
                100,
                bytes(3200),
                "pcm16",
                turn=turn,
            ),
            0,
        )
    runner = SessionGraphRunner()
    outputs = runner.graph_outputs(graph)
    await collect(outputs, 2)
    # Note (Junnan Li): The pacer joins turn 2's two chunks into one; only the latest turn keeps its count.
    assert (pacer.delivered_ms(1), pacer.delivered_ms(2)) == (0, 200)
    await runner.report_delivered(graph, "speaker", 2)
    await runner.report_delivered(graph, "speaker", None)
    [item] = graph.nodes["listener"].inbox.queued
    source, delivered = item.source, item.chunk
    assert source == "speaker" and delivered.turn == 2
    assert delivered.payload == {"type": REPLY_DELIVERED, "audio_ms": 200}
    await outputs.aclose()


@pytest.mark.asyncio
async def test_an_interrupt_naming_a_turn_keeps_the_reply_delivered_its_target_has_not_taken():
    """A dialog interrupted a reply, and a client interrupt of the same turn then dropped the reply.delivered still queued for the dialog with the turn's other chunks, so a dialog waiting for it never answered again."""
    runner = NodeOutputsRunner([])
    nodes = {
        "speaker": SessionNode(
            ("speaker",), ("input",), controls=(ControlEdge("dialog", INTERRUPT),)
        ),
        "dialog": SessionNode(
            ("dialog",),
            ("input", "speaker:session"),
            controls=(ControlEdge("input", INTERRUPT),),
        ),
    }
    graph = SessionGraphRuntime(
        session_identity=SessionIdentity("graph", 1),
        graph=SessionGraph(nodes=nodes, publish={"speaker": ("pcm16", "session")}),
        nodes=node_sessions(nodes, 1),
        limits=SessionLimits(),
        playback=Playback(
            pacers={"speaker": DeliveryPacer(250, asyncio.Event())},
            limits=SessionLimits(),
        ),
        client_sequences={name: {} for name in nodes},
    )
    register_nodes(runner, graph)
    interrupt = control_chunk(INTERRUPT, turn=1)
    turn_done = control_chunk("turn.done", turn=1)
    await runner.put_graph_inbox(
        graph, "dialog", "speaker", turn_done, wire_size(turn_done.to_dict())
    )
    [(_, edge)] = graph.graph.control_targets("dialog", INTERRUPT)
    await runner.control_edge(graph, "speaker", edge, interrupt)
    await runner.control_graph(graph, interrupt, None, False)
    assert [
        (item.source, item.chunk.payload) for item in graph.nodes["dialog"].inbox.queued
    ] == [("speaker", {"type": REPLY_DELIVERED, "audio_ms": 0.0})]


def speaker_audio(turn: int, t_start_ms: float) -> OutputChunk:
    return OutputChunk(
        SessionIdentity("graph:speaker", 1),
        0,
        0,
        "audio",
        t_start_ms,
        100,
        bytes(3200),
        "pcm16",
        turn=turn,
    )


def paced_speaker_runtime(
    runner: SessionGraphRunner, *, open_index: int = 1, include_listener: bool = True
) -> SessionGraphRuntime:
    """A paced speaker the client interrupts and a listener reads controls from, beside a dialog; both the speaker and the dialog publish, and the speaker's node session is registered."""
    nodes = {
        "speaker": SessionNode(
            ("speaker",), ("input",), controls=(ControlEdge("input", "interrupt"),)
        ),
        "dialog": SessionNode(("dialog",), ("input",)),
    }
    if include_listener:
        nodes["listener"] = SessionNode(("listener",), ("speaker:session",))
    output_wake = asyncio.Event()
    graph = SessionGraphRuntime(
        session_identity=SessionIdentity("graph", open_index),
        graph=SessionGraph(
            nodes=nodes,
            publish={
                "speaker": ("pcm16", "session"),
                "dialog": ("text_delta", "session"),
            },
        ),
        nodes=node_sessions(nodes, open_index),
        limits=SessionLimits(),
        playback=Playback(
            output_wake=output_wake,
            pacers={"speaker": DeliveryPacer(250, output_wake)},
            limits=SessionLimits(),
        ),
        client_sequences={name: {} for name in nodes},
    )
    register_nodes(runner, graph)
    return graph


def output_control_runtime(
    runner: SessionGraphRunner,
    *,
    max_output_chunks: int = 4,
    open_index: int = 1,
    include_listener: bool = True,
) -> tuple[SessionGraphRuntime, Session]:
    graph = paced_speaker_runtime(
        runner, open_index=open_index, include_listener=include_listener
    )
    nodes = dict(graph.graph.nodes)
    nodes["speaker"] = replace(
        nodes["speaker"], controls=(ControlEdge("dialog", INTERRUPT),)
    )
    nodes["dialog"] = replace(
        nodes["dialog"], controls=(ControlEdge("input", INTERRUPT),)
    )
    if include_listener:
        nodes["listener"] = replace(
            nodes["listener"], inputs=("speaker:pcm16", "speaker:session")
        )
    graph.graph = replace(graph.graph, nodes=nodes, reply_owner="dialog")
    graph.playback.limits = SessionLimits(max_output_chunks=max_output_chunks)
    runner.graphs[graph.session_identity.id] = graph
    return graph, graph.nodes["dialog"]


def attach_tentative_barge_in_sources(
    runner: SessionGraphRunner, graph: SessionGraphRuntime
) -> tuple[Session, Session]:
    graph.graph = replace(
        graph.graph,
        tentative_barge_in_sources=TentativeBargeInSources(
            speech_boundary_source="vad", transcript_source="asr"
        ),
    )
    graph.tentative_barge_in_sources = graph.graph.tentative_barge_in_sources
    graph.tentative_barge_in_policy = TentativeBargeInPolicy()
    sources = []
    for name in ("vad", "asr"):
        identity = SessionIdentity(f"{graph.session_identity.id}:{name}")
        session = Session(
            session_identity=identity,
            request=OmniRequest(None),
            stages=(name,),
            bindings={},
            limits=SessionLimits(),
        )
        session.conversation, session.name = graph, name
        runner.sessions[identity.id] = session
        sources.append(session)
    return sources[0], sources[1]


@pytest.mark.asyncio
async def test_empty_commit_without_speech_identity_keeps_ordinary_final():
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner)
    _, transcript = attach_tentative_barge_in_sources(runner, graph)

    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append

    recognizer = build(
        {
            "kind": "openai_transcription",
            "base_url": "http://127.0.0.1:8002/v1",
            "model": "test-model",
        }
    )
    [final] = await drain(recognizer, [control_chunk(COMMIT)])

    assert final.payload == {
        "text": "",
        "is_final": True,
    }

    runner.emit_session_output(
        transcript,
        "ordinary-final",
        0,
        final,
    )

    [accepted] = [output for output, _ in transcript.outputs]
    assert accepted.payload == final.payload
    assert not notifications

    dialog = build({"kind": "dialog"})
    dialog.tentative_barge_in = True
    outputs = await drain(dialog, [output_chunk(accepted)])

    assert [control_type(output) for output in outputs] == [TURN_QUEUED, TURN_EMPTY]


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", "Follow-up"], ids=["empty", "nonempty"])
async def test_commit_race_keeps_ordinary_final_and_resolves_shared_utterance_ids(
    text: str,
) -> None:
    class CapturingRecognizer(UtteranceRecognizer):
        def __init__(self) -> None:
            super().__init__()
            self.utterances: list[bytes] = []

        async def utterance(
            self, audio: AsyncIterator[TimedChunk]
        ) -> AsyncIterator[TimedChunk]:
            captured = bytearray()
            async for chunk in audio:
                if isinstance(chunk.payload, bytes):
                    captured.extend(chunk.payload)
                else:
                    pass
            self.utterances.append(bytes(captured))
            yield transcript_chunk(text, True, "English")

    recognizer = CapturingRecognizer()

    async def inputs() -> AsyncIterator[TimedChunk]:
        yield control_chunk(COMMIT)
        yield control_chunk(SPEECH_STARTED, t_ms=0, **{SPEECH_ID: 1})
        yield TimedChunk(AUDIO, 0, 20, 0, bytes(640), format=PCM16)
        yield control_chunk(SPEECH_STARTED, t_ms=20, **{SPEECH_ID: 2})
        yield TimedChunk(AUDIO, 20, 20, 1, bytes(640), format=PCM16)
        yield control_chunk(SPEECH_STOPPED, t_ms=40)

    recognized: list[TimedChunk] = []
    await recognizer.process(inputs(), recognized.append)
    assert len(recognizer.utterances) == 1
    assert len(recognizer.utterances[0]) == 1280
    assert len(recognized) == 2
    ordinary_final, automatic_final_chunk = recognized
    assert ordinary_final.payload == {"text": "", "is_final": True}
    assert TENTATIVE_BARGE_IN_SPEECH_IDS not in ordinary_final.payload
    assert automatic_final_chunk.payload[TENTATIVE_BARGE_IN_SPEECH_IDS] == [1, 2]
    assert SPEECH_ID not in automatic_final_chunk.payload

    runner = NodeOutputsRunner([])
    graph, dialog_session = output_control_runtime(runner, max_output_chunks=16)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append
    bind_reply(runner, dialog_session, 1)

    dialog = build({"kind": "dialog"})
    dialog.tentative_barge_in = True
    dialog_inputs = [transcript_chunk("Earlier question", True)]
    runner.emit_session_output(transcript, "ordinary-final", 0, ordinary_final)
    assert notifications == []
    dialog_inputs.append(output_chunk(transcript.outputs[-1][0]))
    delayed_boundary_inputs = []
    for speech_id in (1, 2):
        runner.emit_session_output(
            boundary,
            f"speech-start-{speech_id}",
            speech_id,
            control_chunk(
                SPEECH_STARTED,
                t_ms=(speech_id - 1) * 20,
                **{SPEECH_ID: speech_id},
            ),
        )
        delayed_boundary_inputs.append(output_chunk(boundary.outputs[-1][0]))
    runner.emit_session_output(transcript, "automatic-final", 1, automatic_final_chunk)
    dialog_inputs.append(output_chunk(transcript.outputs[-1][0]))
    dialog_inputs.extend(delayed_boundary_inputs)
    dialog_inputs.append(control_chunk(TURN_DONE, turn=1))

    expected_controls = (
        [YIELD_OUTPUT, RESUME_OUTPUT]
        if not text
        else [
            YIELD_OUTPUT,
            INTERRUPT,
        ]
    )
    assert [control_type(event) for event in notifications] == expected_controls
    assert [event.turn for event in notifications] == [1, 1]
    assert graph.tentative_barge_in_policy.current_group is None
    assert graph.playback.held_turn is None
    assert graph.playback.active_reply_turn == (None if text else 1)

    dialog_outputs = await drain(dialog, dialog_inputs)
    assert dialog.last_consumed_automatic_final_id == 2
    assert dialog.unresolved_automatic_groups == set()
    assert dialog.pending_automatic_input is None
    queued_turns = [
        output.turn for output in dialog_outputs if control_type(output) == TURN_QUEUED
    ]
    assert queued_turns == ([1, 2, 3] if text else [1, 2])

    prompt_turns = [
        output.turn for output in dialog_outputs if output.format == MESSAGES
    ]
    assert prompt_turns == ([1, 3] if text else [1])

    empty_turns = [
        output.turn for output in dialog_outputs if control_type(output) == TURN_EMPTY
    ]
    assert empty_turns == [2]

    interrupted_turns = [
        output.turn for output in dialog_outputs if control_type(output) == INTERRUPT
    ]
    assert interrupted_turns == ([1] if text else [])

    expected_user_texts = [f"Earlier question {text}" if text else "Earlier question"]
    assert [
        message.content for message in dialog.messages if message.role == "user"
    ] == expected_user_texts


@pytest.mark.asyncio
async def test_session_open_resolves_opt_in_and_rejects_unsupported_modes(
    monkeypatch: pytest.MonkeyPatch,
):
    profile = (
        Path(__file__).resolve().parents[3]
        / "examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-vivian/launch.yaml"
    )
    config = StreamingCascadePipelineConfig.model_validate(
        yaml.safe_load(profile.read_text())
    )
    runner = NodeOutputsRunner([], config.tentative_barge_in_sources_resolver())
    eligible_graph = config.session_graph()
    static_sources = eligible_graph.tentative_barge_in_sources
    assert static_sources is not None
    assert static_sources.reply_admission_target == "tts"
    opened_requests: dict[str, OmniRequest] = {}
    recovery_only_graph = replace(
        eligible_graph,
        tentative_barge_in_sources=replace(static_sources, reply_admission_target=None),
    )

    async def open_nodes(request, graph, limits, session_id):
        opened_requests[session_id] = request
        nodes = {
            name: Session(
                session_identity=SessionIdentity(f"{session_id}:{name}"),
                request=request,
                stages=(name,),
                bindings={},
                limits=limits,
            )
            for name in graph.nodes
        }
        for node in nodes.values():
            runner.sessions[node.session_identity.id] = node
        return nodes

    monkeypatch.setattr(runner, "open_graph_nodes", open_nodes)
    monkeypatch.setattr(runner, "start_graph_tasks", lambda graph: None)

    cases = (
        ("default", eligible_graph, OmniRequest(None), False, False, None),
        (
            "manual",
            eligible_graph,
            OmniRequest(None, {"turn_detection": None}),
            True,
            False,
            None,
        ),
        (
            "unsupported",
            replace(eligible_graph, tentative_barge_in_sources=None),
            OmniRequest(None),
            True,
            False,
            None,
        ),
        (
            "enabled",
            eligible_graph,
            OmniRequest(None),
            True,
            True,
            static_sources.reply_admission_target,
        ),
        (
            "supported-override",
            eligible_graph,
            OmniRequest(
                None,
                {"nodes": {"asr": {"language": "en"}}},
                {"client_tag": "preserved"},
            ),
            True,
            True,
            static_sources.reply_admission_target,
        ),
        (
            "recovery-without-admission",
            recovery_only_graph,
            OmniRequest(None),
            True,
            True,
            None,
        ),
        (
            "replacement-recognizer",
            eligible_graph,
            OmniRequest(
                None,
                {
                    "nodes": {
                        "asr": {
                            "kind": "streaming_transcription",
                            "base_url": "wss://127.0.0.1:8002",
                            "model": "test-model",
                        }
                    }
                },
            ),
            True,
            False,
            None,
        ),
    )
    for (
        session_id,
        session_graph,
        request,
        opted_in,
        expected,
        admission_target,
    ) in cases:
        identity = await runner.open_graph(
            request,
            graph=session_graph,
            limits=None,
            session_id=session_id,
            tentative_barge_in=opted_in,
        )
        runtime = runner.graphs[identity.id]
        assert (runtime.tentative_barge_in_policy is not None) is expected
        assert (runtime.tentative_barge_in_sources is not None) is expected
        metadata = opened_requests[session_id].metadata
        assert runtime.reply_admission_target == admission_target
        if session_id == "supported-override":
            assert metadata["client_tag"] == "preserved"
        else:
            pass
        if expected:
            expected_context = {
                "reply_owner": "dialog",
                "transcript_source": "asr",
            }
            if admission_target is not None:
                expected_context["reply_admission_target"] = admission_target
            else:
                pass
            assert metadata[TENTATIVE_BARGE_IN_METADATA_KEY] == expected_context
        else:
            assert TENTATIVE_BARGE_IN_METADATA_KEY not in metadata

    with pytest.raises(ValueError, match="unknown cascade settings"):
        await runner.open_graph(
            OmniRequest(None, {"unsupported_setting": True}),
            graph=eligible_graph,
            limits=None,
            session_id="invalid-settings",
            tentative_barge_in=True,
        )


def automatic_final(
    speech_ids: list[int],
    text: str,
    language: str | None = None,
    *,
    image: bytes | None = None,
) -> TimedChunk:
    chunk = transcript_chunk(text, True, language)
    chunk = replace(
        chunk,
        payload={**chunk.payload, TENTATIVE_BARGE_IN_SPEECH_IDS: speech_ids},
    )
    if image is None:
        return chunk
    else:
        return replace(chunk, payload={**chunk.payload, "image": image})


def bind_reply(runner: SessionGraphRunner, dialog: Session, turn: int) -> None:
    runner.emit_session_output(
        dialog,
        "prompt",
        0,
        messages_chunk([], turn),
    )


def leave_graph_open(
    monkeypatch: pytest.MonkeyPatch, runner: SessionGraphRunner
) -> None:
    async def close_graph(graph: SessionGraphRuntime) -> None:
        return None

    monkeypatch.setattr(runner, "close_graph", close_graph)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param("stalled_submission", id="submission-deadline"),
        pytest.param("waiting_for_ack", id="shutdown-withheld-ack"),
        pytest.param("acknowledged", id="shutdown-successful-ack"),
    ],
)
async def test_reply_admission_sender_deadline_and_shutdown_cleanup(
    monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """Closing as TTS acknowledges a hold must release the session on Python 3.11."""
    coordinator = Coordinator("inproc://complete", "inproc://abort", "speaker")
    control_plane = RecordingCoordinatorControlPlane()
    coordinator.control_plane = control_plane
    submission_started = asyncio.Event()
    admission_cancelled = asyncio.Event()

    async def submit_to_stage(
        stage: str, endpoint: str, message: SubmitMessage
    ) -> None:
        control_plane.submitted.append((stage, endpoint, message))
        submission_started.set()
        if scenario == "stalled_submission":
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                admission_cancelled.set()
                raise
        else:
            pass

    monkeypatch.setattr(control_plane, "submit_to_stage", submit_to_stage)
    coordinator.register_stage("speaker", "inproc://speaker")

    graph = paced_speaker_runtime(coordinator)
    coordinator.graphs[graph.session_identity.id] = graph
    graph.tentative_barge_in_sources = TentativeBargeInSources(
        "dialog", "dialog", "speaker"
    )
    graph.reply_admission_queue = asyncio.Queue()
    graph.reply_admission_queue.put_nowait(control_chunk(YIELD_OUTPUT, turn=1))
    session = graph.nodes["speaker"]
    if scenario == "stalled_submission":
        session.limits = SessionLimits(operation_timeout_s=0.01)
    else:
        pass
    admission_task = coordinator.graph_task(
        graph, "reply admission sender", coordinator.reply_admission_sender(graph)
    )
    graph.reply_admission_task = admission_task
    graph.tasks.append(admission_task)

    await asyncio.wait_for(submission_started.wait(), OUTPUT_TIMEOUT_S)
    message = control_plane.submitted[-1][2]
    admission_request_id = message.request_id
    admission_future = coordinator.completion_futures[admission_request_id]

    if scenario == "acknowledged":
        await coordinator.handle_completion(
            CompleteMessage(
                request_id=admission_request_id,
                from_stage="speaker",
                success=True,
                result={"applied": True},
            )
        )
    else:
        graph.reply_admission_queue.put_nowait(control_chunk(RESUME_OUTPUT, turn=1))

    if scenario == "stalled_submission":
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(admission_task, OUTPUT_TIMEOUT_S)
    else:
        pass

    await asyncio.wait_for(coordinator.close_graph(graph), OUTPUT_TIMEOUT_S)
    assert admission_cancelled.is_set() is (scenario == "stalled_submission")
    assert isinstance(graph.error, TimeoutError) is (scenario == "stalled_submission")
    if scenario == "acknowledged":
        assert admission_future.result() == {"applied": True}
        assert graph.error is None
    else:
        assert admission_task.cancelled() is (scenario == "waiting_for_ack")
        assert admission_future.cancelled()
    assert graph.reply_admission_queue.empty()
    assert admission_task not in graph.tasks
    assert admission_request_id not in coordinator.requests
    assert admission_request_id not in coordinator.completion_futures
    assert coordinator.sessions == {}


def test_transcript_input_confirmation_does_not_read_its_empty_payload():
    """A transcript input receipt has no payload and must skip transcript inspection."""
    runner = SessionGraphRunner()
    session = Session(
        session_identity=SessionIdentity("transcript-input"),
        request=OmniRequest(None),
        stages=(),
        bindings={},
        limits=SessionLimits(),
    )

    runner.emit_session_output(
        session,
        "transcript",
        0,
        TimedChunk("text", 0, 0, 0, None, TRANSCRIPT_FORMAT),
        kind="input_done",
    )

    output = session.outputs[-1][0]
    assert output.kind == "input_done" and output.payload is None


@pytest.mark.asyncio
async def test_automatic_speech_is_observed_at_ingress_with_exact_pending_membership():
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    queue = asyncio.Queue()
    graph.reply_admission_queue = queue
    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append
    bind_reply(runner, dialog, 1)
    dialog_outputs = len(dialog.outputs)

    for seq, speech_id in enumerate((1, 2, 3)):
        runner.emit_session_output(
            boundary,
            "speech-start",
            seq,
            control_chunk(SPEECH_STARTED, **{SPEECH_ID: speech_id}),
        )
    policy = graph.tentative_barge_in_policy
    assert policy.current_group is not None
    group = policy.current_group
    assert group.pending_speech_ids == {1, 2, 3}
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1)
    ]
    assert queue.qsize() == 1
    assert graph.playback.held_turn == 1

    runner.emit_session_output(transcript, "final", 0, automatic_final([1, 2], ""))
    first_final = transcript.outputs[-1][0]
    assert first_final.payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is False
    assert first_final.payload[TENTATIVE_BARGE_IN_SPEECH_IDS] == [1, 2]
    assert SPEECH_ID not in first_final.payload
    assert policy.current_group is group and group.pending_speech_ids == {3}
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1)
    ]
    assert queue.qsize() == 1
    accepted_finals = len(transcript.outputs)
    runner.emit_session_output(
        transcript, "duplicate-final", 2, automatic_final([1, 2], "")
    )
    assert len(transcript.outputs) == accepted_finals
    assert queue.qsize() == 1

    runner.emit_session_output(transcript, "final", 3, automatic_final([3], ""))
    assert transcript.outputs[-1][0].payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is True
    assert policy.current_group is None
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1),
        (RESUME_OUTPUT, 1),
    ]
    assert queue.qsize() == 2
    assert graph.playback.held_turn is None and graph.playback.active_reply_turn == 1

    for seq, speech_id in enumerate((4, 5), start=4):
        runner.emit_session_output(
            boundary,
            "speech-start",
            seq,
            control_chunk(SPEECH_STARTED, **{SPEECH_ID: speech_id}),
        )
    confirmed_group = policy.current_group
    assert confirmed_group is not None and confirmed_group.pending_speech_ids == {4, 5}
    assert queue.qsize() == 3
    with pytest.raises(RuntimeError, match="does not match pending speech IDs"):
        runner.emit_session_output(
            transcript, "mixed-stale-final", 6, automatic_final([3, 4], "")
        )
    with pytest.raises(RuntimeError, match="does not match pending speech IDs"):
        runner.emit_session_output(
            transcript, "non-prefix-final", 7, automatic_final([5], "")
        )
    assert policy.current_group is confirmed_group
    assert confirmed_group.pending_speech_ids == {4, 5}
    assert policy.latest_final_speech_id == 3
    assert queue.qsize() == 3
    runner.emit_session_output(transcript, "final", 8, automatic_final([4], "yes"))
    assert confirmed_group.pending_speech_ids == {5}
    assert queue.qsize() == 4
    runner.emit_session_output(transcript, "final", 9, automatic_final([5], ""))
    assert policy.current_group is None
    assert queue.qsize() == 4
    admission_events = [queue.get_nowait() for _ in range(queue.qsize())]
    assert [(control_type(event), event.turn) for event in admission_events] == [
        (YIELD_OUTPUT, 1),
        (RESUME_OUTPUT, 1),
        (YIELD_OUTPUT, 1),
        (INTERRUPT, 1),
    ]
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1),
        (RESUME_OUTPUT, 1),
        (YIELD_OUTPUT, 1),
        (INTERRUPT, 1),
    ]
    assert graph.playback.active_reply_turn is None and graph.playback.held_turn is None
    assert len(dialog.outputs) == dialog_outputs


@pytest.mark.asyncio
async def test_multiple_confirmed_groups_fence_older_reply_until_newer_origin_opens():
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append

    for speech_id in (1, 2):
        runner.emit_session_output(
            boundary,
            f"speech-start-{speech_id}",
            speech_id,
            control_chunk(SPEECH_STARTED, **{SPEECH_ID: speech_id}),
        )
        runner.emit_session_output(
            transcript,
            f"confirmed-final-{speech_id}",
            speech_id,
            automatic_final([speech_id], f"Question {speech_id}"),
        )
    else:
        pass

    runner.emit_session_output(
        dialog, "delayed-older-reply", 3, messages_chunk([], 1, origin_group_id=1)
    )
    assert [(control_type(event), event.turn) for event in notifications] == [
        (INTERRUPT, 1)
    ]

    runner.emit_session_output(
        dialog, "newer-origin-reply", 4, messages_chunk([], 2, origin_group_id=2)
    )
    assert [(control_type(event), event.turn) for event in notifications] == [
        (INTERRUPT, 1)
    ]
    assert graph.playback.active_reply_turn == 2


@pytest.mark.asyncio
async def test_a_reply_older_than_what_the_user_said_stops_though_the_user_speaks_again():
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append

    runner.emit_session_output(
        boundary, "start-1", 0, control_chunk(SPEECH_STARTED, **{SPEECH_ID: 1})
    )
    runner.emit_session_output(
        transcript, "confirmed-final", 1, automatic_final([1], "Question")
    )
    runner.emit_session_output(
        boundary, "start-2", 2, control_chunk(SPEECH_STARTED, **{SPEECH_ID: 2})
    )

    runner.emit_session_output(
        dialog, "delayed-older-reply", 3, messages_chunk([], 1, origin_group_id=0)
    )
    runner.emit_session_output(transcript, "empty-final", 4, automatic_final([2], ""))

    assert [(control_type(event), event.turn) for event in notifications] == [
        (INTERRUPT, 1)
    ]
    assert graph.playback.active_reply_turn is None


@pytest.mark.asyncio
async def test_automatic_speech_recovery_metadata_is_isolated_by_owner():
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    nodes = dict(graph.graph.nodes)
    nodes["vad"] = SessionNode(stages=("vad",), inputs=("input",))
    nodes["asr"] = SessionNode(stages=("asr",), inputs=("vad:session",))
    nodes["dialog"] = replace(
        nodes["dialog"],
        inputs=("input", "vad:session", "asr:transcript"),
    )
    nodes["speaker"] = replace(
        nodes["speaker"],
        inputs=("input", "dialog:messages"),
    )
    nodes["listener"] = replace(
        nodes["listener"],
        inputs=("vad:session", "asr:transcript"),
        controls=(ControlEdge("dialog", TURN_STARTED),),
    )
    graph.graph = replace(
        graph.graph,
        nodes=nodes,
        publish={
            **graph.graph.publish,
            "vad": ("session",),
            "asr": ("transcript",),
        },
    )
    graph.nodes["vad"] = boundary
    graph.nodes["asr"] = transcript

    bind_reply(runner, dialog, 7)
    runner.node_outputs = [dialog.outputs[-1][0]]
    await runner.route_graph_outputs(graph, "dialog")
    initial_dialog_outputs = len(dialog.outputs)
    expected_public = {"type": SPEECH_STARTED, "t_ms": 100}
    expected_internal = {
        **expected_public,
        SPEECH_ID: 1,
        TENTATIVE_BARGE_IN_GROUP_ID: 1,
    }

    runner.emit_session_output(
        boundary,
        "speech-start",
        0,
        control_chunk(SPEECH_STARTED, t_ms=100, **{SPEECH_ID: 1}),
    )
    boundary_output = boundary.outputs[-1][0]
    assert boundary_output.payload == expected_internal
    runner.node_outputs = [boundary_output]
    await runner.route_graph_outputs(graph, "vad")
    assert graph.nodes["asr"].inbox.queued[-1].chunk.payload == expected_internal
    assert graph.nodes["dialog"].inbox.queued[-1].chunk.payload == expected_internal

    public_boundary, _, _ = graph.playback.take(asyncio.get_running_loop().time())
    assert public_boundary.payload == expected_public
    assert graph.nodes["listener"].inbox.queued[-1].chunk.payload == expected_public

    image = b"\xff\xd8 recovery frame"
    final = automatic_final([1], "What is the weather", "English", image=image)
    runner.emit_session_output(transcript, "final", 1, final)
    transcript_output = transcript.outputs[-1][0]
    runner.node_outputs = [transcript_output]
    await runner.route_graph_outputs(graph, "asr")
    dialog_final = graph.nodes["dialog"].inbox.queued[-1].chunk
    assert dialog_final.payload == {
        "text": "What is the weather",
        "is_final": True,
        "language": "English",
        "image": image,
        TENTATIVE_BARGE_IN_SPEECH_IDS: [1],
        TENTATIVE_BARGE_IN_GROUP_ID: 1,
        TENTATIVE_BARGE_IN_GROUP_COMPLETE: True,
        TENTATIVE_BARGE_IN_REPLY_TURN: 7,
    }

    public_transcript, _, _ = graph.playback.take(asyncio.get_running_loop().time())
    public_transcript_payload = {
        "text": "What is the weather",
        "is_final": True,
        "language": "English",
        "image": image,
    }
    assert public_transcript.payload == public_transcript_payload
    assert (
        graph.nodes["listener"].inbox.queued[-1].chunk.payload
        == public_transcript_payload
    )

    automatic_dialog = build({"kind": "dialog"})
    automatic_dialog.tentative_barge_in = True
    outputs = await drain(
        automatic_dialog,
        [
            graph.nodes["dialog"].inbox.queued[0].chunk,
            dialog_final,
        ],
    )
    queued, started, prompt = outputs
    assert control_type(queued) == TURN_QUEUED
    assert control_type(started) == TURN_STARTED
    assert prompt.format == MESSAGES
    assert queued.payload[TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID] == 1
    assert started.payload[TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID] == 1
    assert prompt.payload[TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID] == 1

    for seq, event in enumerate(outputs, start=initial_dialog_outputs):
        runner.emit_session_output(dialog, f"dialog-{seq}", seq, event)
    else:
        pass

    runner.node_outputs = [
        output for output, _ in list(dialog.outputs)[initial_dialog_outputs:]
    ]
    await runner.route_graph_outputs(graph, "dialog")

    public_outputs = []
    while (item := graph.playback.take(asyncio.get_running_loop().time())) is not None:
        public_outputs.append(item[0])
    assert [control_type(output) for output in public_outputs] == [TURN_QUEUED]
    assert all(
        TENTATIVE_BARGE_IN_INTERNAL_FIELDS.isdisjoint(output.payload)
        for output in public_outputs
    )

    [target, delivered, *_] = runner.control_calls[0]
    assert len(runner.control_calls) == 1
    assert target == graph.nodes["listener"].session_identity
    assert delivered.turn == started.turn
    assert delivered.payload == {"type": TURN_STARTED}

    expected_prompt = dict(prompt.payload)
    expected_prompt.pop(TENTATIVE_BARGE_IN_ORIGIN_GROUP_ID)
    image_url = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
    assert expected_prompt["messages"][-1]["image_url"] == image_url
    assert graph.nodes["speaker"].inbox.queued[-1].chunk.payload == expected_prompt
    assert graph.playback.active_reply_origin_group_id == 1
    assert graph.playback.take(asyncio.get_running_loop().time()) is None


@pytest.mark.asyncio
async def test_disabled_recovery_preserves_plugin_speech_id():
    runner = NodeOutputsRunner([])
    graph = timeline_runtime(
        runner,
        ("plugin_event",),
        frozenset({("reply", "plugin_event")}),
    )
    payload = {
        "type": "plugin.event",
        SPEECH_ID: 19,
        "payload": {"value": "kept"},
    }
    runner.node_outputs = [
        OutputChunk(
            SessionIdentity("graph:reply"),
            0,
            0,
            "motion",
            0,
            0,
            payload,
            "plugin_event",
        )
    ]

    await runner.route_graph_outputs(graph, "reply")
    published, _, _ = graph.playback.take(asyncio.get_running_loop().time())
    assert published.payload == payload


FRAME_A = b"\x89PNG frame A"
FRAME_B = b"\xff\xd8 frame B"
FRAME_A_URL = "data:image/png;base64," + base64.b64encode(FRAME_A).decode("ascii")
FRAME_B_URL = "data:image/jpeg;base64," + base64.b64encode(FRAME_B).decode("ascii")


@pytest.mark.parametrize(
    ("first_final", "second_final", "expected_text", "expected_image_url"),
    [
        pytest.param(
            automatic_final([1], "What is the weather", "English"),
            automatic_final([2], "in Paris?", "English"),
            "What is the weather in Paris?",
            None,
            id="audio-only-continuation",
        ),
        pytest.param(
            automatic_final([1], "What is the weather", "English", image=FRAME_A),
            automatic_final([2], "in Paris?", "English", image=FRAME_B),
            "What is the weather in Paris?",
            FRAME_B_URL,
            id="newer-valid-frame",
        ),
        pytest.param(
            automatic_final([1], "What is the weather", "English", image=FRAME_A),
            automatic_final([2], "in Paris?", "English"),
            "What is the weather in Paris?",
            FRAME_A_URL,
            id="no-newer-frame",
        ),
        pytest.param(
            automatic_final([1], "What is the weather", "English", image=FRAME_A),
            automatic_final([2], "  ", "German", image=FRAME_B),
            "What is the weather",
            FRAME_A_URL,
            id="empty-continuation-keeps-language-and-image",
        ),
        pytest.param(
            automatic_final([1], "  ", "English", image=FRAME_A),
            automatic_final([2], "What is the weather?", "English"),
            "What is the weather?",
            None,
            id="empty-first-frame-is-not-adopted",
        ),
    ],
)
def test_tentative_continuation_finals_join_in_speech_order_after_cross_routing(
    first_final: TimedChunk,
    second_final: TimedChunk,
    expected_text: str,
    expected_image_url: str | None,
) -> None:
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    runner.emit_session_output(
        boundary, "start-1", 0, control_chunk(SPEECH_STARTED, **{SPEECH_ID: 1})
    )
    runner.emit_session_output(boundary, "stop-1", 1, control_chunk(SPEECH_STOPPED))
    runner.emit_session_output(
        boundary, "start-2", 2, control_chunk(SPEECH_STARTED, **{SPEECH_ID: 2})
    )
    runner.emit_session_output(transcript, "final-1", 3, first_final)
    runner.emit_session_output(boundary, "stop-2", 4, control_chunk(SPEECH_STOPPED))
    runner.emit_session_output(transcript, "final-2", 5, second_final)

    group_id = boundary.outputs[0][0].payload[TENTATIVE_BARGE_IN_GROUP_ID]
    assert boundary.outputs[2][0].payload[TENTATIVE_BARGE_IN_GROUP_ID] == group_id
    assert transcript.outputs[0][0].payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is False
    assert transcript.outputs[1][0].payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is True
    dialog_inputs = [
        boundary.outputs[0][0],
        boundary.outputs[1][0],
        transcript.outputs[0][0],
        boundary.outputs[2][0],
        boundary.outputs[3][0],
        transcript.outputs[1][0],
    ]
    automatic_dialog = build({"kind": "dialog"})
    automatic_dialog.tentative_barge_in = True
    prompt_outputs: list[TimedChunk] = []
    automatic_dialog.emit = prompt_outputs.append
    for dialog_input in dialog_inputs[:3]:
        automatic_dialog.handle(output_chunk(dialog_input))
        automatic_dialog.respond_to_waiting()
    assert not any(
        control_type(output) == TURN_QUEUED or output.format == MESSAGES
        for output in prompt_outputs
    )

    for dialog_input in dialog_inputs[3:]:
        automatic_dialog.handle(output_chunk(dialog_input))
        automatic_dialog.respond_to_waiting()
    assert [control_type(output) for output in prompt_outputs].count(TURN_QUEUED) == 1
    message_prompts = [output for output in prompt_outputs if output.format == MESSAGES]
    assert len(message_prompts) == 1
    assert [
        message.content
        for message in automatic_dialog.messages
        if message.role == "user"
    ] == [expected_text]
    assert message_prompts[0].payload["language"] == "English"
    prompt_user = message_prompts[0].payload["messages"][-1]
    if expected_image_url is None:
        assert "image_url" not in prompt_user
    else:
        assert prompt_user["image_url"] == expected_image_url


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed", [False, True], ids=["unresolved", "confirmed"])
async def test_late_reply_activation_rebinds_only_the_older_input(confirmed: bool):
    """An older reply successor must still be yielded or fenced by the later speech group."""
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append

    def reply_messages(turn: int, origin_group_id: int) -> TimedChunk:
        return messages_chunk([], turn, origin_group_id=origin_group_id)

    runner.emit_session_output(
        boundary,
        "start-while-older-input-waits",
        0,
        control_chunk(SPEECH_STARTED, **{SPEECH_ID: 1}),
    )
    runner.emit_session_output(dialog, "reply-one", 1, reply_messages(1, 0))
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1)
    ]

    runner.emit_session_output(dialog, "stale-reply", 2, reply_messages(0, 1))
    assert (
        graph.playback.active_reply_turn == 1
        and graph.playback.active_reply_origin_group_id == 0
    )
    assert len(notifications) == 1

    if confirmed:
        runner.emit_session_output(
            transcript, "confirm-before-successor", 3, automatic_final([1], "later")
        )
        assert notifications[-1].payload["type"] == INTERRUPT
        runner.emit_session_output(
            dialog, "reply-one-interrupted", 4, control_chunk(TURN_INTERRUPTED, turn=1)
        )
    else:
        runner.emit_session_output(
            dialog, "reply-one-retired", 4, control_chunk(REPLY_RETIRED, turn=1)
        )

    runner.emit_session_output(
        dialog,
        "reply-two-for-same-older-input",
        5,
        reply_messages(2, 0),
    )
    expected = INTERRUPT if confirmed else YIELD_OUTPUT
    assert (control_type(notifications[-1]), notifications[-1].turn) == (expected, 2)
    if not confirmed:
        runner.emit_session_output(
            dialog, "explicit-cancel", 6, control_chunk(INTERRUPT, turn=2)
        )
        runner.emit_session_output(
            dialog, "reply-two-interrupted", 7, control_chunk(TURN_INTERRUPTED, turn=2)
        )
        runner.emit_session_output(
            transcript, "empty-final-after-cancel", 8, automatic_final([1], "")
        )
        assert all(
            not (control_type(event) == RESUME_OUTPUT and event.turn == 2)
            for event in notifications
        )
    else:
        runner.emit_session_output(
            dialog, "reply-two-interrupted", 7, control_chunk(TURN_INTERRUPTED, turn=2)
        )

    before_own_reply = len(notifications)
    runner.emit_session_output(dialog, "reply-for-group-b", 8, reply_messages(3, 1))
    assert len(notifications) == before_own_reply
    assert graph.playback.active_reply_turn == 3 and graph.playback.held_turn is None


@pytest.mark.asyncio
async def test_an_incomplete_confirmed_group_fences_a_delayed_older_reply():
    """A nonempty partial must cancel an older reply before its speech group completes."""
    runner = NodeOutputsRunner([])
    graph, dialog_session = output_control_runtime(runner)
    boundary, transcript = attach_tentative_barge_in_sources(runner, graph)
    dialog = build({"kind": "dialog"})
    dialog.tentative_barge_in = True
    dialog_seq = 0

    async def dialog_step(*inputs: TimedChunk) -> list[TimedChunk]:
        nonlocal dialog_seq
        outputs = await drain(dialog, list(inputs))
        for output in outputs:
            runner.emit_session_output(dialog_session, "dialog", dialog_seq, output)
            dialog_seq += 1
        else:
            pass
        return outputs

    await dialog_step(
        transcript_chunk("Earlier question", True),
        text_chunk("An answer in progress.", 1),
    )
    interrupted_prior_reply = await dialog_step(control_chunk(SPEECH_STARTED))
    assert [control_type(output) for output in interrupted_prior_reply] == [
        INTERRUPT,
        TURN_INTERRUPTED,
    ]
    await dialog_step(
        control_chunk(SPEECH_STOPPED),
        transcript_chunk("Older follow-up", True),
    )

    for speech_id in (1, 2):
        runner.emit_session_output(
            boundary,
            f"speech-start-{speech_id}",
            speech_id,
            control_chunk(SPEECH_STARTED, **{SPEECH_ID: speech_id}),
        )
        await dialog_step(output_chunk(boundary.outputs[-1][0]))
    else:
        pass
    runner.emit_session_output(
        transcript, "first-nonempty-final", 0, automatic_final([1], "Later phrase")
    )
    incomplete_final = transcript.outputs[-1][0]
    assert incomplete_final.payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is False
    await dialog_step(output_chunk(incomplete_final))

    admitted_older_reply = await dialog_step(
        control_chunk(REPLY_DELIVERED, turn=1, audio_ms=0)
    )
    assert [
        control_type(output)
        for output in admitted_older_reply
        if output.turn == 2 and control_type(output) is not None
    ] == [TURN_STARTED, INTERRUPT, TURN_INTERRUPTED]
    assert 2 in graph.playback.interrupted_output
    assert not any(
        control_type(output) == TURN_QUEUED and output.turn == 3
        for output in admitted_older_reply
    )

    runner.emit_session_output(
        transcript, "empty-continuation-final", 1, automatic_final([2], "")
    )
    complete_final = transcript.outputs[-1][0]
    assert complete_final.payload[TENTATIVE_BARGE_IN_GROUP_COMPLETE] is True
    next_input = await dialog_step(output_chunk(complete_final))
    assert sum(control_type(output) == TURN_QUEUED for output in next_input) == 1
    assert any(control_type(output) == TURN_STARTED for output in next_input)
    assert [
        message.content for message in dialog.messages if message.role == "user"
    ] == ["Earlier question Older follow-up Later phrase"]


@pytest.mark.asyncio
async def test_turn_detection_cannot_change_after_tentative_barge_in_admission():
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner)
    attach_tentative_barge_in_sources(runner, graph)

    with pytest.raises(ValueError, match="turn_detection is admission-only"):
        runner.append_graph(
            graph,
            control_chunk(CONFIGURE, turn_detection={"type": "server_vad"}),
        )

    assert graph.next_input == 0
    assert all(not node.inbox.queued for node in graph.nodes.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [REPLY_RETIRED, TURN_EMPTY, TURN_INTERRUPTED])
async def test_reply_retirement_releases_only_the_matching_hold(terminal: str) -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    graph.reply_admission_queue = asyncio.Queue()
    client = Client(runner)
    notifications: list[TimedChunk] = []

    def record_control(event: TimedChunk) -> None:
        if control_type(event) == RESUME_OUTPUT:
            assert graph.playback.active_reply_turn == event.turn
        else:
            pass
        notifications.append(event)

    graph.playback.send_output_control = record_control

    bind_reply(runner, dialog, 1)
    assert graph.playback.active_reply_turn == 1
    assert client.apply_runtime_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    assert graph.playback.held_turn == 1
    before_retire = len(dialog.outputs)
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(terminal, turn=1))
    assert graph.playback.active_reply_turn is None
    assert (
        graph.playback.held_turn is None
        and graph.playback.pacers["speaker"].paused_turn is None
    )
    if terminal == REPLY_RETIRED:
        assert len(dialog.outputs) == before_retire
    else:
        pass

    bind_reply(runner, dialog, 2)
    assert client.apply_runtime_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=2)
    )
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(terminal, turn=1))
    assert graph.playback.active_reply_turn == 2 and graph.playback.held_turn == 2
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(terminal, turn=2))
    assert graph.playback.active_reply_turn is None and graph.playback.held_turn is None
    expected_notifications = [YIELD_OUTPUT]
    if terminal != TURN_INTERRUPTED:
        expected_notifications.append(RESUME_OUTPUT)
    else:
        pass
    expected_notifications.append(YIELD_OUTPUT)
    if terminal != TURN_INTERRUPTED:
        expected_notifications.append(RESUME_OUTPUT)
    else:
        pass
    assert [control_type(event) for event in notifications] == expected_notifications
    assert [
        control_type(graph.reply_admission_queue.get_nowait())
        for _ in range(len(expected_notifications))
    ] == expected_notifications
    assert graph.reply_admission_queue.empty()


@pytest.mark.asyncio
async def test_accepted_eos_releases_a_held_reply_and_drains_it_before_input_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner, include_listener=False)
    leave_graph_open(monkeypatch, runner)
    graph.playback.active_reply_turn = 1
    graph.open_turns.add(1)
    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append

    first = replace(speaker_audio(1, 0), payload=b"A" * 3200)
    second = replace(speaker_audio(1, 100), payload=b"B" * 3200)
    done = reply_output("session", {"type": TURN_DONE}, 1)
    pacer = graph.playback.pacers["speaker"]
    monkeypatch.setattr(pacer, "horizon_ms", lambda now: 1000)
    pacer.offer(first, 10)
    pacer.offer(second, 11)
    pacer.offer(done, 12)
    graph.playback.output_bytes = 33

    outputs = runner.graph_outputs(graph)
    try:
        assert runner.apply_output_control(
            graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
        )
        assert graph.playback.held_turn == 1 and pacer.paused_turn == 1
        assert [output for output, _ in pacer.items] == [first, second, done]

        eos = chunk(0, eos=True)
        assert runner.append_graph(graph, eos) == 0
        assert graph.end_input == eos
        assert graph.playback.held_turn is None and pacer.paused_turn is None
        assert pacer.is_input_ended
        assert [(control_type(event), event.turn) for event in notifications] == [
            (YIELD_OUTPUT, 1),
            (RESUME_OUTPUT, 1),
        ]
        assert not runner.apply_output_control(
            graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
        )

        # This fixture isolates the graph boundary, so it takes the EOS from each node itself, given to the node or still waiting for it.
        for name in ("speaker", "dialog"):
            graph.eos_waiting.pop(name, None)
            graph.nodes[name].inbox.clear()
            runner.confirm_graph_input(graph, name, eos)

        handed = await collect(outputs, 2)
        assert handed[0].payload == first.payload + second.payload
        assert handed[0].duration_ms == 200
        assert handed[0].turn == 1
        assert control_type(handed[1]) == TURN_DONE
        assert handed[1].turn == 1
        await wait_until(
            lambda: [control_type(event) for event in runner.controls] == [TURN_DONE]
        )
        assert graph.playback.active_reply_turn is None
        assert graph.drain_task is not None
        await asyncio.wait_for(graph.drain_task, graph.limits.operation_timeout_s)
        input_done = await anext(outputs)
        assert input_done.kind == "input_done" and input_done.eos
        assert graph.error is None
    finally:
        await outputs.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("has_feedback", [True, False])
async def test_the_end_of_the_input_follows_the_last_turn_end_to_the_nodes_that_read_it(
    monkeypatch: pytest.MonkeyPatch, has_feedback: bool
) -> None:
    """The turn counted as over once the client took its end, so the input's end overtook that end on its way to the dialog that waits for it, and the client heard the input confirmed while the listener had yet to get the turn's end."""
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner)
    leave_graph_open(monkeypatch, runner)
    if has_feedback:
        nodes = dict(graph.graph.nodes)
        feedback = DataEdge("speaker:session", overflow="drop_oldest", feedback=True)
        nodes["dialog"] = replace(nodes["dialog"], inputs=("input", feedback))
        graph.graph = replace(graph.graph, nodes=nodes)
        graph.open_turns.add(1)
    else:
        pass
    graph.playback.pacers["speaker"].offer(
        reply_output("session", {"type": TURN_DONE}, 1), 10
    )
    graph.playback.output_bytes = 10
    eos = chunk(0, eos=True)
    runner.append_graph(graph, eos)
    for name in () if has_feedback else ("dialog", "speaker"):
        graph.nodes[name].inbox.clear()
        runner.confirm_graph_input(graph, name, eos)
    await asyncio.sleep(0)

    outputs = runner.graph_outputs(graph)
    [turn_end] = await collect(outputs, 1)
    assert control_type(turn_end) == TURN_DONE
    listener = graph.nodes["listener"].inbox
    await wait_until(lambda: len(listener.queued) == 1)
    if has_feedback:
        dialog = graph.nodes["dialog"].inbox
        assert [item.source for item in dialog.queued] == ["speaker", GRAPH_INPUT]
    else:
        assert not graph.drain_task.done()
        listener.finish(listener.take())
        graph.drain_wake.set()
        [input_done] = await collect(outputs, 1)
        assert input_done.kind == "input_done" and input_done.eos
    await outputs.aclose()


@pytest.mark.asyncio
async def test_eos_does_not_resume_a_reply_already_interrupted() -> None:
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner, include_listener=False)
    graph.playback.active_reply_turn = 1
    graph.open_turns.add(1)
    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append
    assert runner.apply_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    assert runner.apply_output_control(
        graph.session_identity,
        control_chunk(INTERRUPT, turn=1),
        authoritative_interrupt=True,
    )

    assert runner.append_graph(graph, chunk(0, eos=True)) == 0

    assert graph.end_input is not None
    assert graph.playback.held_turn is None
    assert graph.playback.pacers["speaker"].is_input_ended
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 1),
        (INTERRUPT, 1),
    ]


@pytest.mark.asyncio
async def test_reply_output_controls_reject_stale_and_interrupted_replies() -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    queue = asyncio.Queue()
    graph.reply_admission_queue = queue
    client = Client(runner)
    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append

    assert not runner.apply_output_control(
        graph.session_identity, control_chunk(INTERRUPT, turn=2)
    )
    bind_reply(runner, dialog, 2)
    assert not client.apply_runtime_output_control(
        graph.session_identity, control_chunk(RESUME_OUTPUT, turn=1)
    )
    assert client.apply_runtime_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=2)
    )
    assert not client.apply_runtime_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=2)
    )
    assert client.apply_runtime_output_control(
        graph.session_identity, control_chunk(RESUME_OUTPUT, turn=2)
    )
    assert not client.apply_runtime_output_control(
        graph.session_identity, control_chunk(RESUME_OUTPUT, turn=2)
    )
    accepted_interrupt = control_chunk(INTERRUPT, turn=2, source="dialog")
    assert runner.apply_output_control(graph.session_identity, accepted_interrupt)
    assert (control_type(notifications[-1]), notifications[-1].turn) == (INTERRUPT, 2)
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(TURN_STARTED, turn=2))
    assert graph.playback.active_reply_turn is None
    with pytest.raises(ValueError, match="only yield and resume"):
        client.apply_runtime_output_control(
            graph.session_identity, control_chunk(INTERRUPT, turn=2)
        )
    generic_client = Client(CoordinatorSessions())
    with pytest.raises(ValueError, match="internal output controls"):
        await generic_client.control_session(
            graph.session_identity, control_chunk(YIELD_OUTPUT, turn=2)
        )
    await runner.control_graph(graph, control_chunk(INTERRUPT, turn=2), None, False)
    assert runner.controls == [control_chunk(INTERRUPT, turn=2)]

    runner.node_outputs = [speaker_audio(2, 100)]
    await runner.route_graph_outputs(graph, "speaker")
    assert not graph.playback.pacers["speaker"].items
    assert (
        graph.playback.take(asyncio.get_running_loop().time()) is None
        and graph.playback.output_bytes == 0
    )

    bind_reply(runner, dialog, 3)
    stale = control_chunk(INTERRUPT, turn=1)
    assert not runner.apply_output_control(graph.session_identity, stale)
    await runner.control_graph(graph, stale, None, False)
    assert runner.controls == [control_chunk(INTERRUPT, turn=2), stale]
    assert client.apply_runtime_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=3)
    )
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(INTERRUPT, turn=1))
    assert graph.playback.active_reply_turn == 3 and graph.playback.held_turn == 3
    runner.emit_session_output(dialog, "prompt", 0, control_chunk(INTERRUPT, turn=1))
    assert [(control_type(event), event.turn) for event in notifications] == [
        (YIELD_OUTPUT, 2),
        (RESUME_OUTPUT, 2),
        (INTERRUPT, 2),
        (YIELD_OUTPUT, 3),
        (INTERRUPT, 1),
    ]
    admission_events = [queue.get_nowait() for _ in range(queue.qsize())]
    assert [(control_type(event), event.turn) for event in admission_events] == [
        (YIELD_OUTPUT, 2),
        (RESUME_OUTPUT, 2),
        (INTERRUPT, 2),
        (YIELD_OUTPUT, 3),
        (INTERRUPT, 1),
    ]
    assert admission_events[2].payload == {"type": INTERRUPT}
    assert admission_events[2].format == SESSION_CONTROL


@pytest.mark.parametrize(("turn", "active_turn"), [(None, None), (None, 1), (1, 1)])
@pytest.mark.asyncio
async def test_an_interrupt_preserves_scope_without_purging_dialog_appends(
    turn: int | None, active_turn: int | None
) -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    if active_turn is not None:
        bind_reply(runner, dialog, active_turn)
    semantic_chunk = TimedChunk(
        "text", 0, 0, 0, {"text": "pending"}, TEXT_DELTA, turn=1
    )
    inbox = graph.nodes["dialog"].inbox
    inbox.put("speaker", semantic_chunk, None, 20)

    event = control_chunk(INTERRUPT, turn=turn)
    await runner.control_graph(graph, event, None, True)

    assert runner.controls == [event]
    assert runner.control_calls == [
        (graph.nodes["dialog"].session_identity, event, False, True, ())
    ]
    assert [item.chunk for item in inbox.queued] == [semantic_chunk]
    assert (inbox.admitted, inbox.held_bytes) == (1, 20)
    if turn is None:
        assert not graph.playback.interrupted_output
    else:
        assert graph.playback.interrupted_output[1] == {"speaker": 0.0}


@pytest.mark.parametrize("client_input", [False, True])
@pytest.mark.asyncio
async def test_interrupt_selects_submitted_reply_request_ids(
    client_input: bool,
) -> None:
    runner = NodeOutputsRunner([])
    graph, _ = output_control_runtime(runner)
    speaker = graph.nodes["speaker"]
    submitted = TimedChunk(
        "audio" if client_input else "text",
        0,
        20,
        1,
        bytes(640) if client_input else {"text": "reply"},
        PCM16 if client_input else TEXT_DELTA,
        turn=1,
    )
    speaker.in_flight_append = "submitted"
    speaker.next_input = 3
    speaker.submitted_appends["active-request"] = submitted
    if client_input:
        graph.client_sequences["speaker"][submitted.seq] = 0
    queued_chunk = TimedChunk("text", 0, 0, 2, {"text": "next"}, TEXT_DELTA, turn=2)
    inbox = graph.nodes["speaker"].inbox
    unrelated_bytes = wire_size(queued_chunk.to_dict())
    inbox.put("dialog", queued_chunk, None, unrelated_bytes)

    event = control_chunk(INTERRUPT, turn=1)
    edge = ControlEdge("dialog", INTERRUPT, should_preempt=True)
    await runner.control_edge(graph, "speaker", edge, event)

    request_ids = () if client_input else ("active-request",)
    assert runner.control_calls == [
        (graph.nodes["speaker"].session_identity, event, True, False, request_ids)
    ]
    assert [item.chunk for item in inbox.queued] == [queued_chunk]
    assert (inbox.admitted, inbox.held_bytes) == (1, unrelated_bytes)


@pytest.mark.asyncio
async def test_yield_keeps_new_media_and_terminal_in_fifo_until_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner, max_output_chunks=2)
    bind_reply(runner, dialog, 1)
    leave_graph_open(monkeypatch, runner)
    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append

    first_pcm = b"a" * 3200
    first = replace(speaker_audio(1, 0), payload=first_pcm)
    graph.playback.pacers["speaker"].unsent.append((first, 10))
    graph.playback.output_bytes = 10
    outputs = runner.graph_outputs(graph)
    handed = await anext(outputs)
    assert handed.payload == first_pcm and handed.seq == 0
    assert graph.playback.output_bytes == 0

    assert runner.apply_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    pacer = graph.playback.pacers["speaker"]
    pacer.is_input_ended = True
    second_pcm = b"b" * 3200
    second = replace(speaker_audio(1, 100), payload=second_pcm)
    done = reply_output("session", {"type": TURN_DONE}, 1)
    pacer.offer(second, 11)
    pacer.offer(done, 12)
    graph.playback.output_bytes += 23
    assert pacer.release(asyncio.get_running_loop().time()) == []
    assert runner.apply_output_control(
        graph.session_identity, control_chunk(RESUME_OUTPUT, turn=1)
    )
    resumed = await collect(outputs, 2)

    assert [output.payload for output in resumed[:1]] == [second_pcm]
    assert control_type(resumed[1]) == TURN_DONE
    assert [output.seq for output in resumed] == [1, 2]
    assert pacer.delivered_ms(1) == 200
    assert graph.playback.output_bytes == 0
    assert not pacer.items and not pacer.unsent
    await wait_until(lambda: len(runner.controls) == 1)
    assert control_type(runner.controls[0]) == TURN_DONE
    assert [control_type(event) for event in notifications] == [
        YIELD_OUTPUT,
        RESUME_OUTPUT,
    ]
    await outputs.aclose()


@pytest.mark.asyncio
async def test_yield_retains_unread_audio_prefix_and_terminal_before_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner, max_output_chunks=4)
    bind_reply(runner, dialog, 1)
    leave_graph_open(monkeypatch, runner)
    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append
    pacer = graph.playback.pacers["speaker"]
    pacer.is_input_ended = True
    pcm_a = b"a" * 3200
    pcm_b = b"b" * 3200
    audio_a = replace(speaker_audio(1, 0), payload=pcm_a)
    audio_b = replace(speaker_audio(1, 200), payload=pcm_b)
    done = reply_output("session", {"type": TURN_DONE}, 1)
    for output, size in ((audio_a, 10), (audio_b, 11), (done, 12)):
        pacer.offer(output, size)
    unrelated = reply_output("text_delta", {"text": "next"}, 9)
    graph.playback.unpaced.append((unrelated, 13, "dialog"))
    graph.playback.output_bytes = 46

    assert runner.apply_output_control(
        graph.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    assert len(graph.playback.unpaced) == 1
    assert len(pacer.items) == 3
    outputs = runner.graph_outputs(graph)
    handed_unrelated = await anext(outputs)
    assert handed_unrelated.payload == {"text": "next"}
    assert handed_unrelated.seq == 0
    assert graph.playback.output_bytes == 33

    assert runner.apply_output_control(
        graph.session_identity, control_chunk(RESUME_OUTPUT, turn=1)
    )
    resumed = await collect(outputs, 3)
    assert [output.payload for output in resumed[:2]] == [pcm_a, pcm_b]
    assert control_type(resumed[2]) == TURN_DONE
    assert [output.seq for output in resumed] == [1, 2, 3]
    assert pacer.delivered_ms(1) == 200
    assert graph.playback.output_bytes == 0
    assert not pacer.items and not pacer.unsent
    await wait_until(lambda: len(runner.controls) == 1)
    assert control_type(runner.controls[0]) == TURN_DONE
    assert [control_type(event) for event in notifications] == [
        YIELD_OUTPUT,
        RESUME_OUTPUT,
    ]
    await outputs.aclose()


@pytest.mark.asyncio
async def test_close_releases_a_held_terminal_and_rejects_old_identity_commands() -> (
    None
):
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner)
    client = Client(runner)
    old_identity = graph.session_identity
    bind_reply(runner, dialog, 1)
    pacer = graph.playback.pacers["speaker"]
    pacer.is_input_ended = True
    pacer.offer(speaker_audio(1, 0), 10)
    pacer.offer(reply_output("session", {"type": TURN_DONE}, 1), 12)
    graph.playback.output_bytes = 22

    assert client.apply_runtime_output_control(
        old_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    assert not graph.playback.unpaced and len(pacer.items) == 2

    await asyncio.wait_for(
        runner.close_session(old_identity), graph.limits.operation_timeout_s
    )

    assert not pacer.items and not pacer.unsent
    assert not any(control_type(event) == TURN_DONE for event in runner.controls)
    assert graph.playback.output_bytes == 0
    assert old_identity.id not in runner.graphs
    assert all(
        node.session_identity.id not in runner.sessions for node in graph.nodes.values()
    )

    reopened, reopened_dialog = output_control_runtime(runner, open_index=2)
    bind_reply(runner, reopened_dialog, 1)
    assert not client.apply_runtime_output_control(
        old_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )
    assert reopened.playback.held_turn is None
    assert client.apply_runtime_output_control(
        reopened.session_identity, control_chunk(YIELD_OUTPUT, turn=1)
    )


@pytest.mark.asyncio
async def test_canonical_interrupt_fences_at_ingress_and_uses_the_original_control_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = NodeOutputsRunner([])
    graph, dialog = output_control_runtime(runner, max_output_chunks=4)
    leave_graph_open(monkeypatch, runner)
    notifications: list[TimedChunk] = []
    graph.playback.send_output_control = notifications.append
    dialog_component = build({"kind": "dialog"})
    question = TimedChunk(
        "text", 0, 0, 0, {"text": "question", "is_final": True}, TRANSCRIPT_FORMAT
    )
    reply_text = TimedChunk(
        "text", 0, 0, 0, {"text": "One two. Three four."}, TEXT_DELTA, turn=1
    )
    dialog_outputs = await drain(dialog_component, [question, reply_text])
    await dialog_component.control(
        control_chunk(REPLY_PROGRESS, turn=1, text_end=8, audio_ms=1000)
    )
    await dialog_component.control(
        control_chunk(REPLY_PROGRESS, turn=1, text_end=20, audio_ms=2000)
    )
    for output in dialog_outputs:
        runner.emit_session_output(dialog, "prompt", output.seq, output)
        if control_type(output) == TURN_QUEUED:
            assert graph.playback.active_reply_turn is None

    pacer = graph.playback.pacers["speaker"]
    pacer.is_input_ended = True
    audio = replace(speaker_audio(1, 0), duration_ms=2300)
    done = reply_output("session", {"type": TURN_DONE}, 1)
    pacer.offer(audio, 10)
    pacer.offer(done, 12)
    graph.playback.output_bytes = 22
    outputs = runner.graph_outputs(graph)
    handed_audio, handed_done = await collect(outputs, 2)
    assert handed_audio.payload == audio.payload
    assert control_type(handed_done) == TURN_DONE
    assert graph.playback.active_reply_turn is None
    assert not pacer.items and not pacer.unsent
    assert pacer.delivered_ms(1) == 2300

    for text in ("one", "two", "three", "four"):
        unrelated = reply_output("text_delta", {"text": text}, 9)
        graph.playback.unpaced.append((unrelated, 13, "dialog"))
    graph.playback.output_bytes = 52

    interrupted_outputs = await drain(dialog_component, [control_chunk(SPEECH_STARTED)])
    canonical_interrupt = next(
        output for output in interrupted_outputs if control_type(output) == INTERRUPT
    )
    runner.emit_session_output(
        dialog, "prompt", canonical_interrupt.seq, canonical_interrupt
    )
    canonical_output = dialog.outputs[-1][0]
    assert control_type(canonical_output) == INTERRUPT
    semantic_data = TimedChunk("text", 0, 0, 0, {"text": "history"}, TEXT_DELTA, turn=1)
    await runner.put_graph_inbox(
        graph, "dialog", "input", semantic_data, wire_size(semantic_data.to_dict())
    )
    assert graph.nodes["dialog"].inbox.queued[-1].chunk == semantic_data
    assert [(control_type(event), event.turn) for event in notifications] == [
        (INTERRUPT, 1)
    ]
    assert graph.playback.active_reply_turn is None and graph.playback.held_turn is None
    assert graph.playback.interrupted_output[1]["speaker"] == 2300
    assert graph.nodes["dialog"].inbox.queued[-1].chunk == semantic_data
    assert len(graph.playback.unpaced) + len(pacer.unsent) == 4
    assert graph.playback.output_bytes == 52

    presented_audio = speaker_audio(1, 100)
    runner.node_outputs = [presented_audio]
    await runner.route_graph_outputs(graph, "speaker")
    assert len(graph.playback.unpaced) + len(pacer.unsent) == 4
    assert [
        item.chunk.payload
        for item in graph.nodes["listener"].inbox.queued
        if item.source == "speaker"
        and item.chunk.turn == 1
        and item.chunk.format == PCM16
    ] == [presented_audio.payload]
    assert (
        not graph.playback.pacers["speaker"].items
        and not graph.playback.pacers["speaker"].unsent
    )
    assert graph.playback.output_bytes == 52

    runner.node_outputs = [canonical_output]
    await runner.route_graph_outputs(graph, "dialog")
    assert graph.playback.interrupted_output[1] == {"speaker": 2300}
    assert graph.interrupted_turns["speaker"] == {1}
    assert graph.nodes["dialog"].inbox.queued[-1].chunk == semantic_data

    reader_outputs = len(graph.nodes["listener"].inbox.queued)
    runner.node_outputs = [speaker_audio(1, 200)]
    await runner.route_graph_outputs(graph, "speaker")
    assert len(graph.nodes["listener"].inbox.queued) == reader_outputs
    await wait_until(lambda: len(runner.controls) == 2)
    assert [control_type(event) for event in runner.controls] == [
        TURN_DONE,
        INTERRUPT,
    ]
    assert runner.controls[-1].turn == 1
    assert [
        (item.source, item.chunk.payload)
        for item in graph.nodes["listener"].inbox.queued
    ] == [
        ("speaker", {"type": TURN_DONE}),
        ("speaker", presented_audio.payload),
        ("speaker", {"type": REPLY_DELIVERED, "audio_ms": 2300.0}),
    ]

    handed = await collect(outputs, 4)
    assert [output.payload for output in handed] == [
        {"text": "one"},
        {"text": "two"},
        {"text": "three"},
        {"text": "four"},
    ]
    assert graph.playback.output_bytes == 0

    delivered = graph.nodes["listener"].inbox.queued[-1].chunk
    next_outputs = await drain(
        dialog_component,
        [
            delivered,
            control_chunk(SPEECH_STOPPED),
            TimedChunk(
                "text",
                0,
                0,
                0,
                {"text": "next", "is_final": True},
                TRANSCRIPT_FORMAT,
            ),
        ],
    )
    next_prompt = next(output for output in next_outputs if output.format == MESSAGES)
    assert next_prompt.turn == 2
    assert next_prompt.payload["messages"][-2]["content"] == "One two. Three four.…"
    assert next_prompt.payload["messages"][-1]["content"] == "next"
    runner.emit_session_output(dialog, "prompt", next_prompt.seq, next_prompt)
    assert graph.playback.active_reply_turn == 2

    graph.playback.pacers["speaker"].sent(speaker_audio(2, 0))
    assert graph.playback.pacers["speaker"].delivered_ms(2) == 100
    await runner.report_delivered(graph, "speaker", 1)
    assert graph.nodes["listener"].inbox.queued[-1].chunk.payload == {
        "type": REPLY_DELIVERED,
        "audio_ms": 2300.0,
    }

    await outputs.aclose()


@pytest.mark.asyncio
async def test_an_interrupt_drops_the_turn_output_the_client_has_not_taken():
    """Output of an interrupted turn still queued for a slow client reached it after the interrupt, and reply.delivered came from the queued audio, not from what the client took. A turn.done the client has not taken goes with its turn."""
    runner = NodeOutputsRunner([])
    graph = paced_speaker_runtime(runner)
    pacer = graph.playback.pacers["speaker"]

    async def route(name: str, node_outputs: list[OutputChunk]) -> None:
        runner.node_outputs = node_outputs
        await runner.route_graph_outputs(graph, name)

    taken_audio = speaker_audio(1, 0)
    untaken_audio = speaker_audio(1, 100)
    dialog_text = reply_output("text_delta", {"text": "kept"}, 1)
    speaker_done = reply_output("session", {"type": "turn.done"}, 1)
    dialog_end = reply_output("session", {"type": "turn.interrupted"}, 1)
    outputs = runner.graph_outputs(graph)
    await route("speaker", [taken_audio])
    taken = await collect(outputs, 1)
    await route("dialog", [dialog_text])
    await route("speaker", [untaken_audio, speaker_done])
    interrupt = TimedChunk("control", 0, 0, 0, {"type": "interrupt"}, "session", turn=1)
    await runner.control_graph(graph, interrupt, None, False)
    await route("dialog", [dialog_end])
    taken += await collect(
        outputs, len(graph.playback.unpaced) + len(pacer.items) + len(pacer.unsent)
    )
    assert taken == [
        replace(output, session_identity=graph.session_identity, seq=seq)
        for seq, output in (
            (0, taken_audio),
            (1, dialog_text),
            (2, dialog_end),
        )
    ]
    assert [
        (item.source, item.chunk.payload)
        for item in graph.nodes["listener"].inbox.queued
    ] == [
        ("speaker", {"type": REPLY_DELIVERED, "audio_ms": 100}),
    ]
    assert graph.playback.output_bytes == 0
    await outputs.aclose()


@pytest.mark.asyncio
async def test_a_paced_speakers_readers_hear_its_audio_is_whole_before_its_held_turn_done():
    """A paced node's readers get reply.synthesized right after its audio; its turn.done leaves the pacer only once the time its 100 ms of audio takes to play has passed."""
    runner = NodeOutputsRunner(
        [
            speaker_audio(1, 0),
            reply_output("session", {"type": "reply.synthesized"}, 1),
            reply_output("session", {"type": "turn.done"}, 1),
        ]
    )
    graph, _ = output_control_runtime(runner)
    await runner.route_graph_outputs(graph, "speaker")
    assert [
        control_type(item.chunk) or item.chunk.format
        for item in graph.nodes["listener"].inbox.queued
    ] == ["pcm16", "reply.synthesized"]
    pacer = graph.playback.pacers["speaker"]
    assert [
        [control_type(output) or output.format for output, _ in pacer.release(now)]
        for now in (0.0, 0.099, 0.101)
    ] == [["pcm16"], [], [TURN_DONE]]


@pytest.mark.asyncio
async def test_a_client_reading_at_once_gets_held_reply_audio_in_slices_of_at_least_min_slice_ms():
    """A client that read at once had the held tail of a reply cut again at every read, at a horizon that had moved by a few samples, so a long chunk reached it as tens of thousands of slices."""
    runner = NodeOutputsRunner([])
    graph = paced_speaker_runtime(runner)
    pacer = graph.playback.pacers["speaker"]
    pacer.offer(replace(speaker_audio(1, 0), duration_ms=2000, payload=bytes(64000)), 0)
    outputs = runner.graph_outputs(graph)
    handed: list[OutputChunk] = []

    async def read() -> None:
        async for output in outputs:
            handed.append(output)
            # note (ratish): A real client spends a little time on each output, so the horizon moves between its reads.
            await asyncio.sleep(0.001)

    reading = asyncio.create_task(read())
    await asyncio.sleep(0.05)
    reading.cancel()
    await asyncio.gather(reading, return_exceptions=True)
    assert 1 <= len(handed) <= 2 + 50 // MIN_SLICE_MS


@pytest.mark.asyncio
async def test_output_that_needs_no_pacing_does_not_cut_the_held_reply_audio():
    """Text and input confirmations arriving beside held reply audio made the next read release the pacer again, cutting the held audio at a horizon that had moved only a little."""
    runner = NodeOutputsRunner([])
    graph = paced_speaker_runtime(runner)
    pacer = graph.playback.pacers["speaker"]
    pacer.offer(replace(speaker_audio(1, 0), duration_ms=2000, payload=bytes(64000)), 0)
    outputs = runner.graph_outputs(graph)
    handed: list[OutputChunk] = []

    async def read() -> None:
        async for output in outputs:
            handed.append(output)

    reading = asyncio.create_task(read())
    started_at = asyncio.get_running_loop().time()
    for index in range(40):
        await asyncio.sleep(0.001)
        text = reply_output("text_delta", {"text": str(index)}, 1)
        graph.playback.unpaced.append((text, 0, "dialog"))
        graph.playback.output_wake.set()
        graph.pending_input_done[index] = 1
        runner.confirm_graph_input(graph, "dialog", chunk(index))
    await wait_until(lambda: sum(output.format != PCM16 for output in handed) == 80)
    elapsed_ms = (asyncio.get_running_loop().time() - started_at) * 1000
    reading.cancel()
    await asyncio.gather(reading, return_exceptions=True)
    audio = [output for output in handed if output.format == PCM16]
    assert 1 <= len(audio) <= 2 + elapsed_ms // MIN_SLICE_MS


QUEUED_AUDIO_OF_TURN_1 = (speaker_audio(1, 0), 0, "speaker")
QUEUED_INPUT_DONE = (
    OutputChunk(
        SessionIdentity("graph", 1),
        0,
        0,
        "audio",
        0,
        100,
        None,
        "pcm16",
        kind="input_done",
    ),
    0,
    "speaker",
)
QUEUED_AUDIO_OF_TURN_2 = (speaker_audio(2, 100), 0, "speaker")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("interrupt_turn", "kept_outputs"),
    [
        (
            None,
            [QUEUED_INPUT_DONE, QUEUED_AUDIO_OF_TURN_1, QUEUED_AUDIO_OF_TURN_2],
        ),
        (1, [QUEUED_INPUT_DONE, QUEUED_AUDIO_OF_TURN_2]),
    ],
)
async def test_an_interrupt_drops_the_untaken_audio_only_of_the_turn_it_names(
    interrupt_turn, kept_outputs
):
    """An interrupt naming no turn leaves what waits for the client as it is; one naming a turn drops only that turn's audio."""
    runner = NodeOutputsRunner([])
    graph = paced_speaker_runtime(runner)
    for output, size, _ in (QUEUED_AUDIO_OF_TURN_1, QUEUED_AUDIO_OF_TURN_2):
        graph.playback.pacers["speaker"].unsent.append((output, size))
    graph.playback.unpaced.append(QUEUED_INPUT_DONE)
    interrupt = TimedChunk(
        "control", 0, 0, 0, {"type": "interrupt"}, "session", turn=interrupt_turn
    )
    await runner.control_graph(graph, interrupt, None, False)
    kept = []
    while (item := graph.playback.take(asyncio.get_running_loop().time())) is not None:
        kept.append(item)
    assert kept == kept_outputs


class TurnFront(SessionHooks):
    """Makes each client chunk the unit of a new turn and answers the client's interrupt with one naming the current turn."""

    def __init__(self) -> None:
        self.turns: dict[SessionIdentity, int] = {}
        self.emitters: dict[SessionIdentity, ChunkEmitter] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.turns[session_identity] = 0

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        self.emitters[session_identity] = emit

    def close(self, session_identity: SessionIdentity) -> None:
        self.turns.pop(session_identity)
        self.emitters.pop(session_identity)

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        turn = self.turns[session_identity]
        self.emitters[session_identity](control_chunk(INTERRUPT, turn=turn))

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        self.turns[context.session_identity] += 1
        turn = self.turns[context.session_identity]
        unit = TimedChunk(CONTROL, 0, 0, chunk.seq, {}, format="unit", turn=turn)
        self.emitters[context.session_identity](unit)
        return payload


class HeldRelay(SessionHooks):
    """The source holds turn 1 until it is cancelled and then hands on what it has, a payload the sink cannot take."""

    def __init__(self, name: str, events: Queue[StageEvent]) -> None:
        self.name = name
        self.events = events

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        pass

    def close(self, session_identity: SessionIdentity) -> None:
        pass

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        self.events.put(("append", self.name, context.session_identity.id, chunk.turn))
        if self.name == "source" and chunk.turn == 1:
            context.cancelled.wait(OUTPUT_TIMEOUT_S)
            payload.data = {}
        elif self.name == "source":
            payload.data = {"turn": chunk.turn}
        else:
            reply = {"turn": payload.data["turn"]}
            context.emit(TimedChunk("text", 0, 0, chunk.seq, reply, format="text"))
        return payload


def create_preempt_stage(name: str, events: Queue[StageEvent]) -> SessionScheduler:
    if name == "front":
        return SessionScheduler(TurnFront())
    else:
        return SessionScheduler(HeldRelay(name, events))


def preempt_graph() -> SessionGraph:
    return SessionGraph(
        nodes={
            "front": SessionNode(
                ("front",), ("input",), controls=(ControlEdge("input", INTERRUPT),)
            ),
            "relay": SessionNode(
                ("source", "sink"),
                ("front:unit",),
                controls=(ControlEdge("front", INTERRUPT, should_preempt=True),),
            ),
        },
        publish={"relay": ("text",)},
    )


@pytest.mark.asyncio
async def test_a_preempting_interrupt_drops_its_turn_at_every_owner_of_the_target(
    tmp_path,
):
    """The source sends no completion for the turn it dropped, so turn 2 follows only because the interrupt completes it."""
    factory = f"{__name__}.create_preempt_stage"
    async with pipeline(
        tmp_path,
        other_terminals=("front",),
        factories={"source": factory, "sink": factory, "front": factory},
    ) as (coordinator, events, _):
        coordinator.session_graph = preempt_graph()
        identity = await coordinator.open_session(OmniRequest(None))
        outputs = coordinator.session_outputs(identity)
        log: list[StageEvent] = []

        def has_appended(stage: str, turn: int) -> bool:
            log.extend(event_log(events))
            return any(
                event[0:2] == ("append", stage) and event[3] == turn for event in log
            )

        await coordinator.append_session(identity, chunk(0))
        await wait_until(lambda: has_appended("source", 1))
        await coordinator.control_session(identity, control_chunk(INTERRUPT))
        await coordinator.append_session(identity, chunk(1))
        received = []
        while not any(output.format == "text" for output in received):
            received.append(await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S))
        assert [output.payload for output in received if output.format == "text"] == [
            {"turn": 2}
        ]
        assert has_appended("sink", 2) and not has_appended("sink", 1)
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)


def fragment_runtime(
    sessions: SessionGraphRunner, limits: SessionLimits
) -> tuple[SessionGraphRuntime, Session]:
    """A graph whose reader node takes writer units, with the reader's node session registered as the graph's node and not pumped."""
    session = Session(
        session_identity=SessionIdentity("graph:reader"),
        request=OmniRequest(None),
        stages=("first", "last"),
        bindings={},
        limits=limits,
    )
    sessions.sessions[session.session_identity.id] = session
    graph = SessionGraphRuntime(
        session_identity=SessionIdentity("graph"),
        graph=SessionGraph(
            nodes={
                "writer": SessionNode(("writer",), ("input",)),
                "reader": SessionNode(("first", "last"), ("writer:unit",)),
            },
            publish={},
        ),
        nodes={**node_sessions(("writer",)), "reader": session},
        limits=limits,
        playback=Playback(limits=limits),
        client_sequences={"writer": {}, "reader": {}},
    )
    sessions.graphs[graph.session_identity.id] = graph
    return graph, session


def blob_unit(turn: int, size: int) -> TimedChunk:
    blob = random.Random(turn).randbytes(size)
    return TimedChunk(CONTROL, 0, 0, 0, {"blob": blob}, format="unit", turn=turn)


@pytest.mark.asyncio
async def test_a_node_chunk_over_max_chunk_bytes_enters_its_reader_as_fragments():
    sessions = SessionGraphRunner()
    graph, reader = fragment_runtime(sessions, SessionLimits(max_chunk_bytes=1024))
    unit = blob_unit(1, 5000)
    reader.inbox.put("writer", unit, None, 0)
    appends = list(sessions.take_input(reader, reader.inbox.queued[0]))
    next_seq = reader.next_input
    assert next_seq == len(appends) > 1
    assert [chunk.seq for chunk, _, _ in appends] == list(range(next_seq))
    assert [continues for _, continues, _ in appends] == [True] * (next_seq - 1) + [
        False
    ]
    assert all(wire_size(chunk.to_dict()) <= 1024 for chunk, _, _ in appends)
    restored = join_fragments([chunk for chunk, _, _ in appends])
    assert restored == replace(unit, seq=next_seq - 1)


@pytest.mark.asyncio
async def test_a_turn_interrupted_at_the_reader_takes_no_more_fragments():
    sessions = SessionGraphRunner()
    graph, reader = fragment_runtime(
        sessions, SessionLimits(max_chunk_bytes=1024, max_pending_chunks=2)
    )
    reader.inbox.put("writer", blob_unit(1, 5000), None, 0)
    appends = sessions.take_input(reader, reader.inbox.queued[0])
    taken = [next(appends), next(appends)]
    graph.interrupted_turns["reader"] = {1}
    assert list(appends) == []
    assert reader.next_input == 2
    assert [continues for _, continues, _ in taken] == [True, True]


@pytest.mark.asyncio
async def test_an_interrupt_drops_the_turns_unsent_fragments(monkeypatch):
    sessions = SessionGraphRunner()
    graph, reader = fragment_runtime(
        sessions, SessionLimits(max_chunk_bytes=1024, max_pending_chunks=2)
    )
    controlled = []

    async def control_node(session, *args, **kwargs) -> None:
        controlled.append(session.session_identity)

    # note (luojiaxuan): the reader's node session has no running stages, so the control it forwards is recorded instead.
    monkeypatch.setattr(sessions, "control_node", control_node)
    reader.inbox.put("writer", blob_unit(1, 5000), None, 0)
    unit = reader.inbox.take()
    appends = sessions.take_input(reader, unit)
    taken = [next(appends), next(appends)]
    await sessions.control_edge(
        graph,
        "reader",
        ControlEdge("writer", INTERRUPT),
        replace(control_chunk(INTERRUPT, turn=1), format="session"),
    )
    assert list(appends) == [] and len(taken) == 2
    assert reader.inbox.held_chunks == 1 and not reader.inbox.queued
    reader.inbox.finish(unit)
    assert reader.inbox.held_chunks == 0
    assert controlled == [graph.nodes["reader"].session_identity]


@pytest.mark.parametrize(
    ("t_start_ms", "seen_modalities", "error", "message"),
    [
        (math.inf, {}, ValueError, "input timing must be finite"),
        (0.0, {AUDIO: 0.0}, QueueFullError, ""),
    ],
    ids=["non_finite_timing", "over_max_modalities"],
)
def test_a_node_input_its_node_session_cannot_take_fails_at_the_take(
    t_start_ms, seen_modalities, error, message
):
    """A node's chunk with timing that is not finite, or of a modality past the node session's max_modalities, fails the node when the pump takes it, as the node session's admission refused it."""
    sessions = SessionGraphRunner()
    graph, reader = fragment_runtime(sessions, SessionLimits(max_modalities=1))
    reader.modality_end_ms.update(seen_modalities)
    unit = replace(blob_unit(1, 100), t_start_ms=t_start_ms)
    reader.inbox.put("writer", unit, None, 0)
    with pytest.raises(error, match=message):
        list(sessions.take_input(reader, reader.inbox.queued[0]))


class BlobWriter(SessionHooks):
    """Makes each client chunk the unit of a new turn, a blob of the size the chunk names."""

    def __init__(self) -> None:
        self.turns: dict[SessionIdentity, int] = {}
        self.emitters: dict[SessionIdentity, ChunkEmitter] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.turns[session_identity] = 0

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        self.emitters[session_identity] = emit

    def close(self, session_identity: SessionIdentity) -> None:
        self.turns.pop(session_identity)
        self.emitters.pop(session_identity)

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        self.turns[context.session_identity] += 1
        turn = self.turns[context.session_identity]
        unit = replace(blob_unit(turn, chunk.payload["size"]), seq=chunk.seq)
        self.emitters[context.session_identity](unit)
        return payload


class BlobReader(SessionHooks):
    """Each owner records the turn of every append it runs; the last answers with the digest of the blob it sees."""

    def __init__(self, name: str, events: Queue[StageEvent]) -> None:
        self.name = name
        self.events = events

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        pass

    def close(self, session_identity: SessionIdentity) -> None:
        pass

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        self.events.put(("append", self.name, context.session_identity.id, chunk.turn))
        if self.name == "sink":
            digest = hashlib.sha256(chunk.payload["blob"]).hexdigest()
            context.emit(
                TimedChunk("text", 0, 0, chunk.seq, {"digest": digest}, format="text")
            )
        else:
            pass
        payload.data = {}
        return payload


def create_blob_stage(name: str, events: Queue[StageEvent]) -> SessionScheduler:
    if name == "front":
        return SessionScheduler(BlobWriter())
    else:
        return SessionScheduler(BlobReader(name, events))


@pytest.mark.asyncio
async def test_a_node_chunk_over_max_chunk_bytes_reaches_every_owner_of_its_reader_whole(
    tmp_path,
):
    factory = f"{__name__}.create_blob_stage"
    async with pipeline(
        tmp_path,
        other_terminals=("front",),
        factories={"source": factory, "sink": factory, "front": factory},
    ) as (coordinator, events, _):
        coordinator.session_graph = SessionGraph(
            nodes={
                "front": SessionNode(("front",), ("input",)),
                "relay": SessionNode(("source", "sink"), ("front:unit",)),
            },
            publish={"relay": ("text",)},
        )
        identity = await coordinator.open_session(
            OmniRequest(None), limits=SessionLimits(max_chunk_bytes=65536)
        )
        outputs = coordinator.session_outputs(identity)
        sizes = (300_000, 1000)
        for seq, size in enumerate(sizes):
            await coordinator.append_session(
                identity, TimedChunk(CONTROL, 0, 0, seq, {"size": size}, format="size")
            )
        received = []
        while len(received) < len(sizes):
            output = await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S)
            if output.format == "text":
                received.append(output.payload["digest"])
            else:
                pass
        assert received == [
            hashlib.sha256(blob_unit(turn, size).payload["blob"]).hexdigest()
            for turn, size in enumerate(sizes, start=1)
        ]
        log: list[StageEvent] = []

        def appended_turns(stage: str) -> list[int]:
            log.extend(event_log(events))
            return [event[3] for event in log if event[0:2] == ("append", stage)]

        await wait_until(lambda: appended_turns("sink") == [1, 2])
        assert appended_turns("source") == [1, 2]
        await outputs.aclose()
        await wait_until(lambda: not coordinator.sessions and not coordinator.graphs)
