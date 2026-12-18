# SPDX-License-Identifier: Apache-2.0
"""Gated synthetic stages over spawned owners, and a session graph opened on them."""

from __future__ import annotations

import multiprocessing
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Event
from pathlib import Path

from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SessionGraph,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import (
    INTERRUPT,
    TOOL,
    TOOL_RESPONSE,
    TURN_INTERRUPTED,
    control_type,
)
from sglang_omni.scheduling.session import (
    DEFAULT_MAX_OPEN_SESSIONS,
    ChunkEmitter,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from tests.unit_test.fixtures.session_outputs import control_chunk
from tests.unit_test.fixtures.session_pipeline import (
    StageEvent,
    event_log,
    pipeline,
    wait_until,
)

GATE_POLL_S = 0.01
# Every edge holds one chunk and every node session one pending append, so a held node backs its edges up at once.
LIMITS = SessionLimits(max_pending_chunks=1)
SPEECH_STARTED = {"text": "speech_started"}
SPEECH_STOPPED = {"text": "speech_stopped"}
FACTORY = f"{__name__}.create_edge_stage"
SCRIPTED_NODES = frozenset({"reply", "aligner", "dialog"})


@dataclass
class EdgeState:
    fail: bool
    interrupted: set[int | None] = field(default_factory=set)


class EdgeHooks(SessionHooks):
    """Answers each text input with name(text) once the node's push gate is open; an interrupt silences the turn it names."""

    def __init__(self, name: str, events: Queue[StageEvent], gates: dict[str, Event]):
        self.name = name
        self.events = events
        self.push_gate = gates[f"{name}.push"]
        self.control_gate = gates[f"{name}.control"]
        self.states: dict[SessionIdentity, EdgeState] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.events.put(("open", self.name, session_identity.id))
        self.states[session_identity] = EdgeState(
            fail=request.params.get("fail") == self.name
        )

    def close(self, session_identity: SessionIdentity) -> None:
        self.events.put(("close", self.name, session_identity.id))
        self.states.pop(session_identity)

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        state = self.states[context.session_identity]
        text = chunk.payload["text"]
        self.events.put(
            ("append", self.name, context.session_identity.id, f"{chunk.format}:{text}")
        )
        while not self.push_gate.wait(GATE_POLL_S):
            if context.cancelled.is_set():
                return payload
            else:
                pass
        if state.fail:
            raise RuntimeError(f"{self.name} failed")
        elif chunk.turn in state.interrupted or context.cancelled.is_set():
            pass
        else:
            context.emit(
                TimedChunk(
                    chunk.modality,
                    chunk.t_start_ms,
                    chunk.duration_ms,
                    chunk.seq,
                    {"text": f"{self.name}({text})"},
                    format=chunk.format,
                    turn=chunk.turn,
                )
            )
        return payload

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        self.events.put(
            (
                "control",
                self.name,
                session_identity.id,
                control_type(event) or event.format,
            )
        )
        self.control_gate.wait()
        if control_type(event) == INTERRUPT:
            self.states[session_identity].interrupted.add(event.turn)
        else:
            pass


class FrontHooks(SessionHooks):
    """Emits an interrupt and then turn.interrupted of the chunk's turn when it hears SPEECH_STARTED, and hands the turn's audio on as one text at SPEECH_STOPPED, as a dialog node does."""

    def __init__(self) -> None:
        self.emitters: dict[SessionIdentity, ChunkEmitter] = {}
        self.heard: list[str] = []

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        pass

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        self.emitters[session_identity] = emit

    def close(self, session_identity: SessionIdentity) -> None:
        self.emitters.pop(session_identity)

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        if chunk.payload == SPEECH_STARTED:
            for event in (INTERRUPT, TURN_INTERRUPTED):
                context.emit(
                    control_chunk(
                        event, chunk.t_start_ms, seq=chunk.seq, turn=chunk.turn
                    )
                )
        elif chunk.payload == SPEECH_STOPPED:
            text = " ".join(self.heard)
            self.heard.clear()
            context.emit(
                replace(chunk, modality="text", payload={"text": text}, format="text")
            )
        else:
            self.heard.append(chunk.payload["text"])
        return payload


class ToolHooks(SessionHooks):
    """Answers each tool call with an empty tool_response of the call's turn."""

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        pass

    def close(self, session_identity: SessionIdentity) -> None:
        pass

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        context.emit(
            TimedChunk(
                TOOL,
                chunk.t_start_ms,
                0,
                chunk.seq,
                {"responses": []},
                TOOL_RESPONSE,
                turn=chunk.turn,
            )
        )
        return payload


class ScriptHooks(SessionHooks):
    """Records each input and control with its payload and answers the nth input with the nth output list the request's script gives its node, once the node's push gate is open."""

    def __init__(self, name: str, events: Queue[StageEvent], gates: dict[str, Event]):
        self.name = name
        self.events = events
        self.push_gate = gates[f"{name}.push"]
        self.scripts: dict[SessionIdentity, list[list[TimedChunk]]] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.events.put(("open", self.name, session_identity.id))
        self.scripts[session_identity] = [
            [TimedChunk.from_dict(output) for output in outputs]
            for outputs in request.params["script"].get(self.name, [])
        ]

    def close(self, session_identity: SessionIdentity) -> None:
        self.events.put(("close", self.name, session_identity.id))
        self.scripts.pop(session_identity)

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        self.events.put(
            (
                "append",
                self.name,
                context.session_identity.id,
                (chunk.format, chunk.payload, chunk.turn),
            )
        )
        while not self.push_gate.wait(GATE_POLL_S):
            if context.cancelled.is_set():
                return payload
            else:
                pass
        script = self.scripts[context.session_identity]
        if script:
            for output in script.pop(0):
                context.emit(output)
        else:
            pass
        return payload

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        self.events.put(
            ("control", self.name, session_identity.id, (event.payload, event.turn))
        )


def create_edge_stage(
    name: str,
    events: Queue[StageEvent],
    gates: dict[str, Event],
    max_open_sessions: int,
) -> SessionScheduler:
    if name == "front":
        hooks = FrontHooks()
    elif name == "tool":
        hooks = ToolHooks()
    elif name in SCRIPTED_NODES:
        hooks = ScriptHooks(name, events, gates)
    else:
        hooks = EdgeHooks(name, events, gates)
    return SessionScheduler(hooks, max_open_sessions=max_open_sessions)


class Gates:
    """One push and one control gate per node, open unless a test holds them."""

    def __init__(self, names: tuple[str, ...]) -> None:
        context = multiprocessing.get_context("spawn")
        self.events: dict[str, Event] = {}
        for name in names:
            for kind in ("push", "control"):
                gate = context.Event()
                gate.set()
                self.events[f"{name}.{kind}"] = gate

    def hold(self, name: str, kind: str = "push") -> None:
        self.events[f"{name}.{kind}"].clear()

    def release(self, name: str, kind: str = "push") -> None:
        self.events[f"{name}.{kind}"].set()


class Log:
    """The stage events seen so far, read from the workers' queue on demand."""

    def __init__(self, events: Queue[StageEvent]) -> None:
        self.events = events
        self.seen: list[StageEvent] = []

    def read(self) -> list[StageEvent]:
        self.seen.extend(event_log(self.events))
        return self.seen

    def of(self, kind: str, name: str) -> list[str]:
        return [event[-1] for event in self.read() if event[:2] == (kind, name)]

    def names(self, kind: str) -> list[str]:
        return [event[1] for event in self.read() if event[0] == kind]


@asynccontextmanager
async def open_graph(
    tmp_path: Path,
    graph: SessionGraph,
    names: tuple[str, ...],
    params: dict[str, object] | None = None,
    limits: SessionLimits = LIMITS,
    max_open_sessions: int = DEFAULT_MAX_OPEN_SESSIONS,
) -> AsyncIterator[tuple[Coordinator, SessionIdentity, Gates, Log]]:
    gates = Gates(names)
    async with pipeline(
        tmp_path,
        names=list(names),
        factories={name: FACTORY for name in names},
        factory_kwargs={"gates": gates.events, "max_open_sessions": max_open_sessions},
    ) as (coordinator, events, _):
        coordinator.session_graph = graph
        identity = await coordinator.open_session(
            OmniRequest(None, params=params or {}), limits=limits
        )
        log = Log(events)
        try:
            yield coordinator, identity, gates, log
        finally:
            for name in names:
                gates.release(name)
                gates.release(name, "control")
            if identity.id in coordinator.graphs:
                await coordinator.close_session(identity)
            else:
                pass
            await wait_until(
                lambda: not coordinator.sessions and not coordinator.graphs
            )


def script_params(scripts: dict[str, list[list[TimedChunk]]]) -> dict[str, object]:
    """Request params that make each scripted node answer its nth input with the nth list of outputs."""
    return {
        "script": {
            name: [[output.to_dict() for output in outputs] for outputs in lists]
            for name, lists in scripts.items()
        }
    }
