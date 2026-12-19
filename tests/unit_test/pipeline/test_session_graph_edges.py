# SPDX-License-Identifier: Apache-2.0
"""Session graph edges over spawned stage owners: bounds, order, interruption fencing and control delivery."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import pytest

from sglang_omni.admission import QueueFullError
from sglang_omni.config.session_audio import REALTIME_MAX_PENDING_CHUNKS
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.profiler.event_recorder import get_recorder
from sglang_omni.proto import OmniRequest
from sglang_omni.proto.session import (
    ControlEdge,
    DataEdge,
    OutputChunk,
    SessionGraph,
    SessionIdentity,
    SessionLimits,
    SessionNode,
    TimedChunk,
)
from sglang_omni.proto.streams import (
    CONFIGURE,
    INTERRUPT,
    PCM16,
    REPLY_PROGRESS,
    SESSION_CONTROL,
    SPEECH_ID,
    TEXT_DELTA,
    TOOL,
    TOOL_CALL,
    TOOL_RESPONSE,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_STARTED,
    control_type,
)
from tests.unit_test.fixtures.session_graph_pipeline import (
    LIMITS,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    open_graph,
    script_params,
)
from tests.unit_test.fixtures.session_outputs import control_chunk
from tests.unit_test.fixtures.session_pipeline import block_session_cleanup, wait_until

OUTPUT_TIMEOUT_S = 5
APPEND_RETRY_S = 0.01
# A chunk crosses an inbox, a node session, a stage process and its pump; this outlasts those hops.
SETTLE_S = 0.3


def text_chunk(text: str, seq: int, turn: int | None = None) -> TimedChunk:
    return TimedChunk("text", seq * 20, 20, seq, {"text": text}, "text", turn=turn)


def speech_chunk(seq: int, turn: int, payload: dict = SPEECH_STARTED) -> TimedChunk:
    return TimedChunk("audio", seq * 20, 20, seq, payload, "pcm16", turn=turn)


async def settle() -> None:
    """Let every hop run until it blocks."""
    await asyncio.sleep(SETTLE_S)


def cascade_graph(order: tuple[str, ...] = ("front", "llm", "tts")) -> SessionGraph:
    interrupt = ControlEdge("front", INTERRUPT, should_preempt=True)
    nodes = {
        "front": SessionNode(("front",), ("input:pcm16",)),
        "llm": SessionNode(("llm",), ("input:text",), controls=(interrupt,)),
        "tts": SessionNode(("tts",), ("llm:text",), controls=(interrupt,)),
    }
    return SessionGraph({name: nodes[name] for name in order}, {"tts": ("text",)})


def dialog_graph() -> SessionGraph:
    """A dialog-like front that publishes its turn controls and feeds the llm, which takes its interrupt as a preempting control."""
    interrupt = ControlEdge("front", INTERRUPT, should_preempt=True)
    return SessionGraph(
        {
            "front": SessionNode(("front",), ("input:pcm16",)),
            "llm": SessionNode(("llm",), ("front:text",), controls=(interrupt,)),
        },
        {"front": (SESSION_CONTROL,), "llm": ("text",)},
    )


def edge_graph(edge: DataEdge) -> SessionGraph:
    return SessionGraph(
        {
            "src": SessionNode(("src",), ("input:text",)),
            "sink": SessionNode(("sink",), (edge,)),
        },
        {"sink": ("text",)},
    )


async def append(
    coordinator: Coordinator, identity: SessionIdentity, chunk: TimedChunk
) -> None:
    """Append as a client does: a full edge rejects the append, and the client retries."""
    while True:
        try:
            await coordinator.append_session(identity, chunk)
            return
        except QueueFullError:
            await asyncio.sleep(APPEND_RETRY_S)


async def next_data(outputs: AsyncIterator[OutputChunk]) -> OutputChunk:
    while (
        output := await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S)
    ).kind != "data":
        pass
    return output


async def data_until_input_done(
    outputs: AsyncIterator[OutputChunk], input_seq: int
) -> list[OutputChunk]:
    """The data outputs the client reads until the input input_seq is confirmed."""
    data: list[OutputChunk] = []
    while (
        output := await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S)
    ).kind != "input_done" or output.input_seq != input_seq:
        if output.kind == "data":
            data.append(output)
        else:
            pass
    return data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "max_pending_chunks, queued_appends",
    [(1, 1), (REALTIME_MAX_PENDING_CHUNKS, 2)],
    ids=["no_unsent_appends", "unsent_appends"],
)
async def test_interrupt_drops_queued_stale_output_but_not_the_next_turn(
    tmp_path, max_pending_chunks, queued_appends
):
    """Declared downstream first, the nodes still open upstream first, take the interrupt upstream first and close downstream first.

    With the realtime pending limit, the interrupt meets appends of the turn that the target's node session has not sent yet, and drops them. The client's EOS still drains the graph afterwards.
    """
    graph = cascade_graph(order=("tts", "llm", "front"))
    async with open_graph(
        tmp_path,
        graph,
        ("front", "llm", "tts"),
        limits=SessionLimits(max_pending_chunks=max_pending_chunks),
    ) as (coordinator, identity, gates, log):
        assert log.names("open") == ["llm", "tts"]
        outputs = coordinator.session_outputs(identity)
        gates.hold("tts")
        for seq in range(3):
            await append(coordinator, identity, text_chunk(f"old{seq}", seq, turn=1))
        await wait_until(lambda: len(log.of("append", "llm")) == 3)
        await settle()
        assert log.of("append", "tts") == ["text:llm(old0)"]
        tts_node = coordinator.sessions[coordinator.graphs[identity.id].nodes["tts"].id]
        await wait_until(lambda: len(tts_node.inbox.queued) == queued_appends)
        await append(coordinator, identity, speech_chunk(3, turn=1))
        await wait_until(lambda: log.names("control") == ["llm", "tts"])
        gates.release("tts")
        await append(coordinator, identity, text_chunk("new", 4, turn=2))
        output = await next_data(outputs)
        assert output.payload == {"text": "tts(llm(new))"}
        assert log.of("append", "tts") == ["text:llm(old0)", "text:llm(new)"]
        await append(
            coordinator, identity, replace(text_chunk("end", 5, turn=2), eos=True)
        )
        while (
            output := await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S)
        ).kind != "input_done" or output.input_seq != 5:
            pass
        await outputs.aclose()
        await coordinator.close_session(identity)
        await wait_until(lambda: log.names("close") == ["tts", "llm"])


@pytest.mark.asyncio
async def test_input_arriving_during_interrupt_waits_and_is_not_fenced(tmp_path):
    async with open_graph(tmp_path, cascade_graph(), ("front", "llm", "tts")) as (
        coordinator,
        identity,
        gates,
        log,
    ):
        outputs = coordinator.session_outputs(identity)
        gates.hold("llm", "control")
        await append(coordinator, identity, speech_chunk(0, turn=1))
        await wait_until(lambda: "llm" in log.names("control"))
        await append(coordinator, identity, text_chunk("new", 1, turn=2))
        await settle()
        assert log.of("append", "llm") == []
        gates.release("llm", "control")
        output = await next_data(outputs)
        assert output.payload == {"text": "tts(llm(new))"}
        await outputs.aclose()


@pytest.mark.asyncio
async def test_an_owner_slow_to_take_an_interrupt_holds_neither_the_input_acks_nor_the_stop(
    tmp_path,
):
    """While an owner of the interrupted node has not yet taken the preempting interrupt, the client still hears turn.interrupted and has its input confirmed, and the node's next input waits for the interrupt."""
    async with open_graph(tmp_path, dialog_graph(), ("front", "llm")) as (
        coordinator,
        identity,
        gates,
        log,
    ):
        outputs = coordinator.session_outputs(identity)
        stopped_turns: list[int | None] = []
        confirmed_inputs: list[int] = []

        async def hear_the_stop_and_the_confirmations() -> None:
            while not stopped_turns or confirmed_inputs != [0, 1]:
                output = await anext(outputs)
                if output.kind == "input_done":
                    confirmed_inputs.append(output.input_seq)
                elif control_type(output) == TURN_INTERRUPTED:
                    stopped_turns.append(output.turn)
                else:
                    pass

        gates.hold("llm", "control")
        try:
            await append(coordinator, identity, speech_chunk(0, turn=1))
            await wait_until(lambda: "llm" in log.names("control"))
            await append(
                coordinator, identity, speech_chunk(1, turn=2, payload={"text": "new"})
            )
            hearing = asyncio.create_task(hear_the_stop_and_the_confirmations())
            # A timed-out read of the outputs would close the session behind the held owner, so this wait leaves the read running.
            heard_while_held, _ = await asyncio.wait(
                {hearing}, timeout=OUTPUT_TIMEOUT_S
            )
            await append(
                coordinator, identity, speech_chunk(2, turn=2, payload=SPEECH_STOPPED)
            )
            await settle()
            appended_before_the_interrupt = log.of("append", "llm")
        finally:
            gates.release("llm", "control")
        await asyncio.wait_for(hearing, OUTPUT_TIMEOUT_S)
        assert heard_while_held == {hearing}
        assert stopped_turns == [1]
        assert appended_before_the_interrupt == []
        while (
            output := await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S)
        ).format != "text":
            pass
        assert output.payload == {"text": "llm(new)"}
        await wait_until(lambda: log.of("append", "llm") == ["text:new"])
        await outputs.aclose()


@pytest.mark.asyncio
async def test_drop_oldest_edge_keeps_newest_without_blocking_producer(tmp_path):
    graph = edge_graph(DataEdge("src:text", capacity=2, overflow="drop_oldest"))
    async with open_graph(tmp_path, graph, ("src", "sink")) as (
        coordinator,
        identity,
        gates,
        log,
    ):
        outputs = coordinator.session_outputs(identity)
        gates.hold("sink")
        await append(coordinator, identity, text_chunk("0", 0))
        await wait_until(lambda: log.of("append", "sink") == ["text:src(0)"])
        for seq in range(1, 5):
            await append(coordinator, identity, text_chunk(str(seq), seq))
        receipts = [
            (await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S)).input_seq
            for _ in range(5)
        ]
        assert receipts == [0, 1, 2, 3, 4]
        gates.release("sink")
        await wait_until(lambda: len(log.of("append", "sink")) == 3)
        await settle()
        assert log.of("append", "sink") == ["text:src(0)", "text:src(3)", "text:src(4)"]
        await outputs.aclose()


@pytest.mark.asyncio
async def test_a_drop_oldest_client_edge_keeps_the_newest_input_and_never_rejects(
    tmp_path,
):
    graph = SessionGraph(
        {
            "rt": SessionNode(
                ("rt",), (DataEdge("input", capacity=2, overflow="drop_oldest"),)
            )
        },
        {"rt": ("text",)},
    )
    async with open_graph(tmp_path, graph, ("rt",)) as (
        coordinator,
        identity,
        gates,
        log,
    ):
        outputs = coordinator.session_outputs(identity)
        gates.hold("rt")
        await coordinator.append_session(identity, text_chunk("0", 0))
        await wait_until(lambda: log.of("append", "rt") == ["text:0"])
        for seq in range(1, 5):
            await coordinator.append_session(identity, text_chunk(str(seq), seq))
        dropped = [
            (await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S)).input_seq
            for _ in range(2)
        ]
        assert dropped == [1, 2]
        gates.release("rt")
        received = [
            await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S) for _ in range(6)
        ]
        assert log.of("append", "rt") == ["text:0", "text:3", "text:4"]
        assert sorted(o.input_seq for o in received if o.kind == "input_done") == [
            0,
            3,
            4,
        ]
        await outputs.aclose()


@pytest.mark.asyncio
async def test_a_tool_response_on_a_control_edge_passes_the_queued_audio(tmp_path):
    graph = SessionGraph(
        {
            "chat": SessionNode(
                ("chat",),
                (DataEdge("input:pcm16", capacity=2),),
                controls=(ControlEdge("tool", TOOL_RESPONSE),),
            ),
            "tool": SessionNode(("tool",), (f"input:{TOOL_CALL}",)),
        },
        {"chat": ("pcm16",)},
    )
    async with open_graph(tmp_path, graph, ("chat", "tool")) as (
        coordinator,
        identity,
        gates,
        log,
    ):
        gates.hold("chat")

        def frame(seq: int) -> TimedChunk:
            return TimedChunk("audio", seq * 20, 20, seq, {"text": f"f{seq}"}, "pcm16")

        await append(coordinator, identity, frame(0))
        await wait_until(lambda: log.of("append", "chat") == ["pcm16:f0"])
        for seq in (1, 2):
            await coordinator.append_session(identity, frame(seq))
        with pytest.raises(QueueFullError):
            await coordinator.append_session(identity, frame(3))
        call = TimedChunk("tool", 60, 0, 3, {"calls": []}, TOOL_CALL, turn=1)
        await coordinator.append_session(identity, call)
        await settle()
        assert log.of("append", "chat") == ["pcm16:f0"]
        gates.release("chat")
        await wait_until(lambda: len(log.of("append", "chat")) == 3)
        assert [
            event[2:]
            for event in log.read()
            if event[1] == "chat" and event[0] != "open"
        ] == [
            (identity.id + ":chat", "pcm16:f0"),
            (identity.id + ":chat", TOOL_RESPONSE),
            (identity.id + ":chat", "pcm16:f1"),
            (identity.id + ":chat", "pcm16:f2"),
        ]


@pytest.mark.asyncio
async def test_blocking_edge_holds_producer_until_consumer_drains(tmp_path):
    graph = edge_graph(DataEdge("src:text", capacity=1))
    async with open_graph(tmp_path, graph, ("src", "sink")) as (
        coordinator,
        identity,
        gates,
        log,
    ):
        outputs = coordinator.session_outputs(identity)
        gates.hold("sink")
        await append(coordinator, identity, text_chunk("0", 0))
        await wait_until(lambda: log.of("append", "sink") == ["text:src(0)"])
        for seq in (1, 2):
            await append(coordinator, identity, text_chunk(str(seq), seq))
        receipts = [
            (await asyncio.wait_for(anext(outputs), OUTPUT_TIMEOUT_S)).input_seq
            for _ in range(2)
        ]
        await settle()
        assert receipts == [0, 1]
        assert coordinator.graphs[identity.id].inboxes["sink"].counts["src"] == 2
        gates.release("sink")
        await wait_until(lambda: len(log.of("append", "sink")) == 3)
        assert log.of("append", "sink") == ["text:src(0)", "text:src(1)", "text:src(2)"]
        await outputs.aclose()


@pytest.mark.asyncio
async def test_node_failure_fails_outputs_and_closes_the_rest(tmp_path):
    graph = cascade_graph(order=("tts", "llm", "front"))
    async with open_graph(
        tmp_path, graph, ("front", "llm", "tts"), params={"fail": "llm"}
    ) as (coordinator, identity, _, log):
        outputs = coordinator.session_outputs(identity)
        assert log.names("open") == ["llm", "tts"]
        await append(coordinator, identity, text_chunk("boom", 0, turn=1))
        # The failing append and the read the stage closes race to report it; the client sees one of them.
        with pytest.raises(
            RuntimeError, match="llm failed|session owner 'llm' closed the session"
        ):
            await next_data(outputs)
        await wait_until(lambda: not coordinator.graphs)
        assert sorted(log.names("close")) == ["llm", "tts"]
        with pytest.raises(ValueError, match="unknown or stale session"):
            await coordinator.append_session(identity, text_chunk("late", 1, turn=1))


@pytest.mark.asyncio
async def test_an_open_waits_for_a_closing_session_to_free_its_stage(
    tmp_path, monkeypatch
):
    """A client that closed its session and opened the next one at once was refused with QueueFullError: the close had not reached the full stage yet.

    The open now waits for that close. With no session closing, it still fails with QueueFullError at once.
    """
    graph = SessionGraph(
        {"rt": SessionNode(("rt",), ("input:text",))}, {"rt": ("text",)}
    )
    async with open_graph(tmp_path, graph, ("rt",), max_open_sessions=1) as (
        coordinator,
        first,
        _,
        _,
    ):
        with pytest.raises(QueueFullError):
            await asyncio.wait_for(
                coordinator.open_session(OmniRequest(None), limits=LIMITS),
                OUTPUT_TIMEOUT_S,
            )
        entered, release = block_session_cleanup(monkeypatch, coordinator)
        closing = asyncio.create_task(coordinator.close_session(first))
        await entered.wait()
        opening = asyncio.create_task(
            coordinator.open_session(
                OmniRequest(None), limits=LIMITS, session_id="next"
            )
        )
        await wait_until(
            lambda: "next:rt" in coordinator.sessions
            and coordinator.sessions["next:rt"].is_closing
        )
        release.set()
        await closing
        second = await asyncio.wait_for(opening, OUTPUT_TIMEOUT_S)
        await coordinator.close_session(second)


@pytest.mark.asyncio
async def test_an_interrupted_node_publishes_only_the_end_of_the_interrupted_turn(
    tmp_path,
):
    graph = SessionGraph(
        {
            "reply": SessionNode(
                ("reply",), ("input",), controls=(ControlEdge("input", INTERRUPT),)
            )
        },
        {"reply": (TEXT_DELTA, SESSION_CONTROL)},
    )
    reply = [
        TimedChunk("text", 0, 0, 0, {"text": "stale"}, TEXT_DELTA, turn=1),
        control_chunk(TURN_DONE, turn=1),
        control_chunk(TURN_INTERRUPTED, turn=1),
        TimedChunk("text", 0, 0, 0, {"text": "next"}, TEXT_DELTA, turn=2),
    ]
    async with open_graph(
        tmp_path, graph, ("reply",), params=script_params({"reply": [reply]})
    ) as (coordinator, identity, gates, log):
        outputs = coordinator.session_outputs(identity)
        gates.hold("reply")
        await append(coordinator, identity, text_chunk("go", 0))
        await wait_until(lambda: len(log.of("append", "reply")) == 1)
        interrupt = control_chunk(INTERRUPT, turn=1)
        control = asyncio.create_task(coordinator.control_session(identity, interrupt))
        await asyncio.sleep(0)
        gates.release("reply")
        published = await data_until_input_done(outputs, 0)
        await asyncio.wait_for(control, OUTPUT_TIMEOUT_S)
        assert [(output.payload, output.turn) for output in published] == [
            ({"type": TURN_INTERRUPTED}, 1),
            ({"text": "next"}, 2),
        ]
        assert log.of("control", "reply") == [(interrupt.payload, 1)]
        await outputs.aclose()


@pytest.mark.asyncio
async def test_a_producer_held_on_a_full_edge_drops_a_turn_interrupted_meanwhile(
    tmp_path,
):
    """A chunk that waits for room on a reader's edge reaches neither the client nor a later reader once its turn is interrupted during the wait."""
    interrupt = ControlEdge("input", INTERRUPT)
    graph = SessionGraph(
        {
            "reply": SessionNode(("reply",), ("input",), controls=(interrupt,)),
            "reader": SessionNode(
                ("reader",),
                (DataEdge(f"reply:{TEXT_DELTA}", capacity=1),),
                controls=(interrupt,),
            ),
            "observer": SessionNode(("observer",), (f"reply:{TEXT_DELTA}",)),
        },
        {"reply": (TEXT_DELTA, SESSION_CONTROL)},
    )
    reply = [
        TimedChunk("text", 0, 0, 0, {"text": text}, TEXT_DELTA, turn=1)
        for text in ("first", "second", "third")
    ] + [
        control_chunk(TURN_INTERRUPTED, turn=1),
        TimedChunk("text", 0, 0, 0, {"text": "next"}, TEXT_DELTA, turn=2),
    ]
    async with open_graph(
        tmp_path,
        graph,
        ("reply", "reader", "observer"),
        params=script_params({"reply": [reply]}),
    ) as (coordinator, identity, gates, log):
        outputs = coordinator.session_outputs(identity)
        gates.hold("reader")
        await append(coordinator, identity, text_chunk("go", 0))
        published = [await next_data(outputs) for _ in range(2)]
        await settle()
        control = asyncio.create_task(
            coordinator.control_session(identity, control_chunk(INTERRUPT, turn=1))
        )
        published += await data_until_input_done(outputs, 0)
        gates.release("reader")
        await asyncio.wait_for(control, OUTPUT_TIMEOUT_S)
        await wait_until(lambda: len(log.of("append", "observer")) == 3)
        assert [(output.payload, output.turn) for output in published] == [
            ({"text": "first"}, 1),
            ({"text": "second"}, 1),
            ({"type": TURN_INTERRUPTED}, 1),
            ({"text": "next"}, 2),
        ]
        assert log.of("append", "observer") == [
            "text_delta:first",
            "text_delta:second",
            "text_delta:next",
        ]
        await outputs.aclose()


@pytest.mark.asyncio
async def test_an_output_of_a_graph_of_one_node_names_the_input_that_produced_it(
    tmp_path,
):
    """An output of a graph of one node carries the client input the stage answered, not the latest one."""
    graph = SessionGraph(
        {"reply": SessionNode(("reply",), ("input",))}, {"reply": (TEXT_DELTA,)}
    )
    answer = [TimedChunk("text", 0, 0, 0, {"text": "first"}, TEXT_DELTA)]
    async with open_graph(
        tmp_path, graph, ("reply",), params=script_params({"reply": [answer]})
    ) as (coordinator, identity, gates, log):
        outputs = coordinator.session_outputs(identity)
        gates.hold("reply")
        await append(coordinator, identity, text_chunk("go", 0))
        await wait_until(lambda: len(log.of("append", "reply")) == 1)
        await append(coordinator, identity, text_chunk("next", 1))
        gates.release("reply")
        output = await next_data(outputs)
        assert (output.payload, output.input_seq) == ({"text": "first"}, 0)
        await outputs.aclose()


@pytest.mark.asyncio
async def test_a_control_for_named_stages_reaches_them_on_a_graph_of_one_node(
    tmp_path,
):
    """A control that names stages reaches those stages of a graph of one node, as on a route."""
    graph = SessionGraph({"rt": SessionNode(("rt",), ("input",))}, {"rt": ("text",)})
    async with open_graph(tmp_path, graph, ("rt",)) as (coordinator, identity, _, log):
        result = TimedChunk(TOOL, 0, 0, 0, {"responses": []}, TOOL_RESPONSE)
        await coordinator.control_session(identity, result, stages=["rt"])
        await wait_until(lambda: log.of("control", "rt") == [TOOL_RESPONSE])


def configurable_graph() -> SessionGraph:
    """One node that reads the client input and takes the client's configure."""
    return SessionGraph(
        {
            "rt": SessionNode(
                ("rt",), ("input",), controls=(ControlEdge("input", CONFIGURE),)
            )
        },
        {"rt": ("text",)},
    )


@pytest.mark.asyncio
async def test_a_client_control_follows_the_input_sent_before_it_on_a_graph_of_one_node(
    tmp_path,
):
    """A client control on a graph of one node reaches the stage after the input appended before it, as on a route."""
    async with open_graph(tmp_path, configurable_graph(), ("rt",)) as (
        coordinator,
        identity,
        gates,
        log,
    ):
        gates.hold("rt")
        await append(coordinator, identity, text_chunk("0", 0))
        await wait_until(lambda: log.of("append", "rt") == ["text:0"])
        await append(coordinator, identity, text_chunk("1", 1))
        control = asyncio.create_task(
            coordinator.control_session(identity, control_chunk(CONFIGURE))
        )
        await settle()
        gates.release("rt")
        await asyncio.wait_for(control, OUTPUT_TIMEOUT_S)

        def stage_operations() -> list[tuple[str, str]]:
            return [
                (event[0], event[-1])
                for event in log.read()
                if event[1] == "rt" and event[0] in ("append", "control")
            ]

        await wait_until(lambda: len(stage_operations()) == 3)
        assert stage_operations() == [
            ("append", "text:0"),
            ("append", "text:1"),
            ("control", CONFIGURE),
        ]


@pytest.mark.asyncio
async def test_a_client_control_waiting_for_earlier_input_ends_when_the_graph_closes(
    tmp_path,
):
    async with open_graph(tmp_path, configurable_graph(), ("rt",)) as (
        coordinator,
        identity,
        gates,
        log,
    ):
        gates.hold("rt")
        await append(coordinator, identity, text_chunk("0", 0))
        await wait_until(lambda: log.of("append", "rt") == ["text:0"])
        await append(coordinator, identity, text_chunk("1", 1))
        control = asyncio.create_task(
            coordinator.control_session(identity, control_chunk(CONFIGURE))
        )
        await settle()
        closing = asyncio.create_task(coordinator.close_session(identity))
        with pytest.raises(RuntimeError, match="session is closing"):
            await asyncio.wait_for(control, OUTPUT_TIMEOUT_S)
        gates.release("rt")
        await asyncio.wait_for(closing, OUTPUT_TIMEOUT_S)


@pytest.mark.asyncio
async def test_a_graph_of_one_node_records_when_a_client_input_was_ready(tmp_path):
    """A graph of one node records the readiness of a client input for the node's append, as a route does."""
    graph = SessionGraph({"rt": SessionNode(("rt",), ("input",))}, {"rt": ("text",)})
    recorder = get_recorder()
    async with open_graph(tmp_path, graph, ("rt",)) as (coordinator, identity, _, _):
        outputs = coordinator.session_outputs(identity)
        path = recorder.start("graph-ready", str(tmp_path / "events"), "coordinator")
        try:
            await coordinator.append_session(
                identity,
                text_chunk("0", 0),
                ready_timestamp_ns=100,
                ready_run_id="graph-ready",
            )
            await data_until_input_done(outputs, 0)
        finally:
            recorder.stop(wait=True)
        await outputs.aclose()
    events = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    (admitted,) = [
        event for event in events if event["event_name"] == "session_unit_admitted"
    ]
    assert [
        (
            event["request_id"],
            event["timestamp_ns"],
            event["metadata"]["session_id"],
            event["metadata"]["input_seq"],
        )
        for event in events
        if event["event_name"] == "session_unit_ready"
    ] == [(admitted["request_id"], 100, f"{identity.id}:rt", 0)]


def stamped_motion(t_start_ms: float, turn: int | None) -> TimedChunk:
    """An 800 ms block of a motion stream its node stamps on the input timeline, with the reply turn it shows or none while it listens."""
    return TimedChunk(
        "motion", t_start_ms, 800, 0, b"pose", "stamped_motion", turn=turn
    )


def timeline_graph(publish: tuple[str, ...]) -> SessionGraph:
    """One reply node on the shared timeline whose stamped motion is a plugin stream; the client interrupts it."""
    return SessionGraph(
        {
            "reply": SessionNode(
                ("reply",), ("input",), controls=(ControlEdge("input", INTERRUPT),)
            )
        },
        {"reply": publish},
        shared_timeline=True,
        plugin_streams=frozenset({("reply", "stamped_motion")}),
    )


def input_audio(seq: int, t_start_ms: float, duration_ms: float) -> TimedChunk:
    return TimedChunk("audio", t_start_ms, duration_ms, seq, b"pcm", PCM16)


def timeline(outputs: list[OutputChunk]) -> list[tuple[str | None, float]]:
    return [
        (control_type(output) or output.format, output.t_start_ms) for output in outputs
    ]


@pytest.mark.asyncio
async def test_a_stream_on_the_input_timeline_keeps_its_stamps_and_moves_no_reply_clock(
    tmp_path,
):
    """A plugin stream keeps its node's input-timeline stamps, so a reply's start neither shifts it nor waits for it, and turn.done never waits for it."""

    def audio(turn: int) -> TimedChunk:
        return TimedChunk("audio", 0, 100, 0, bytes(3200), PCM16, turn=turn)

    first = [
        stamped_motion(0.0, None),
        stamped_motion(800.0, None),
        control_chunk(TURN_STARTED, turn=1),
        audio(1),
        stamped_motion(1600.0, 1),
        audio(1),
        stamped_motion(2400.0, 1),
        control_chunk(TURN_DONE, turn=1),
    ]
    second = [
        control_chunk(TURN_STARTED, turn=2),
        audio(2),
        stamped_motion(3200.0, 2),
    ]
    async with open_graph(
        tmp_path,
        timeline_graph((PCM16, "stamped_motion", SESSION_CONTROL)),
        ("reply",),
        params=script_params({"reply": [first, second]}),
    ) as (coordinator, identity, gates, log):
        outputs = coordinator.session_outputs(identity)
        await append(coordinator, identity, input_audio(0, 0, 1000))
        published = [await next_data(outputs) for _ in range(len(first))]
        assert timeline(published) == [
            ("stamped_motion", 0.0),
            ("stamped_motion", 800.0),
            (TURN_STARTED, 1000.0),
            (PCM16, 1000.0),
            ("stamped_motion", 1600.0),
            (PCM16, 1100.0),
            ("stamped_motion", 2400.0),
            (TURN_DONE, 1200.0),
        ]
        await append(coordinator, identity, input_audio(1, 1000, 1000))
        published = [await next_data(outputs) for _ in range(len(second))]
        assert timeline(published) == [
            (TURN_STARTED, 2000.0),
            (PCM16, 2000.0),
            ("stamped_motion", 3200.0),
        ]
        await outputs.aclose()


@pytest.mark.asyncio
async def test_an_interrupt_drops_the_interrupted_turn_of_a_stream_on_the_input_timeline(
    tmp_path,
):
    reply = [
        stamped_motion(1600.0, 1),
        control_chunk(TURN_INTERRUPTED, turn=1),
        stamped_motion(2400.0, None),
    ]
    async with open_graph(
        tmp_path,
        timeline_graph(("stamped_motion", SESSION_CONTROL)),
        ("reply",),
        params=script_params({"reply": [reply]}),
    ) as (coordinator, identity, gates, log):
        outputs = coordinator.session_outputs(identity)
        gates.hold("reply")
        await append(coordinator, identity, input_audio(0, 0, 600))
        await wait_until(lambda: len(log.of("append", "reply")) == 1)
        control = asyncio.create_task(
            coordinator.control_session(identity, control_chunk(INTERRUPT, turn=1))
        )
        await asyncio.sleep(0)
        gates.release("reply")
        published = await data_until_input_done(outputs, 0)
        await asyncio.wait_for(control, OUTPUT_TIMEOUT_S)
        assert timeline(published) == [
            (TURN_INTERRUPTED, 600.0),
            ("stamped_motion", 2400.0),
        ]
        await outputs.aclose()


def report_graph() -> SessionGraph:
    """A reply node whose session output the aligner reads, and a dialog that takes the aligner's progress on a control edge; the reply and the aligner publish session."""
    return SessionGraph(
        {
            "reply": SessionNode(("reply",), ("input",)),
            "aligner": SessionNode(("aligner",), (f"reply:{SESSION_CONTROL}",)),
            "dialog": SessionNode(
                ("dialog",),
                ("input",),
                controls=(ControlEdge("aligner", REPLY_PROGRESS),),
            ),
        },
        {"reply": (SESSION_CONTROL,), "aligner": (SESSION_CONTROL,)},
    )


@pytest.mark.asyncio
async def test_a_report_reaches_the_client_only_from_a_node_no_node_reads(tmp_path):
    progress = {"type": REPLY_PROGRESS, "text_end": 4, "audio_ms": 500.0}
    aligned = {"type": REPLY_PROGRESS, "text_end": 4, "audio_ms": 400.0}
    scripts = {
        "reply": [
            [
                control_chunk(REPLY_PROGRESS, turn=1, text_end=4, audio_ms=500.0),
                control_chunk(TURN_STARTED, turn=1),
            ]
        ],
        "aligner": [
            [control_chunk(REPLY_PROGRESS, turn=1, text_end=4, audio_ms=400.0)]
        ],
    }
    async with open_graph(
        tmp_path,
        report_graph(),
        ("reply", "aligner", "dialog"),
        params=script_params(scripts),
    ) as (coordinator, identity, gates, log):
        outputs = coordinator.session_outputs(identity)
        await append(coordinator, identity, text_chunk("go", 0))
        published = []
        while len(published) < 2:
            output = await next_data(outputs)
            published.append((output.payload, output.turn))
        await wait_until(lambda: len(log.of("append", "aligner")) == 2)
        await wait_until(lambda: len(log.of("control", "dialog")) == 1)
        assert sorted(published, key=str) == sorted(
            [({"type": TURN_STARTED}, 1), (aligned, 1)], key=str
        )
        assert log.of("append", "aligner") == [
            (SESSION_CONTROL, progress, 1),
            (SESSION_CONTROL, {"type": TURN_STARTED}, 1),
        ]
        assert log.of("control", "dialog") == [(aligned, 1)]
        await outputs.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "control",
    [{"type": "reply.sentence", "language": "English"}, {"type": "reply.synthesized"}],
    ids=["sentence", "synthesized"],
)
async def test_what_the_synthesizer_tells_other_nodes_reaches_its_readers_but_never_the_client(
    tmp_path, control
):
    """reply.sentence and reply.synthesized are only for the nodes that read the speech; as ordinary controls the client would get them as events the realtime API does not define."""
    reply = [
        TimedChunk("control", 0, 0, 0, control, SESSION_CONTROL, turn=1),
        control_chunk(TURN_STARTED, turn=1),
    ]
    async with open_graph(
        tmp_path,
        report_graph(),
        ("reply", "aligner", "dialog"),
        params=script_params({"reply": [reply]}),
    ) as (coordinator, identity, gates, log):
        outputs = coordinator.session_outputs(identity)
        await append(coordinator, identity, text_chunk("go", 0))
        published = await next_data(outputs)
        await wait_until(lambda: len(log.of("append", "aligner")) == 2)
        assert (published.payload, published.turn) == ({"type": TURN_STARTED}, 1)
        assert log.of("append", "aligner") == [
            (SESSION_CONTROL, control, 1),
            (SESSION_CONTROL, {"type": TURN_STARTED}, 1),
        ]
        await outputs.aclose()


@pytest.mark.asyncio
async def test_disabled_recovery_preserves_plugin_speech_id(tmp_path):
    graph = SessionGraph(
        {
            "reply": SessionNode(
                ("reply",), ("input",), controls=(ControlEdge("input", INTERRUPT),)
            )
        },
        {"reply": ("plugin_event",)},
        shared_timeline=True,
        plugin_streams=frozenset({("reply", "plugin_event")}),
    )
    payload = {"type": "plugin.event", SPEECH_ID: 19, "payload": {"value": "kept"}}
    reply = [TimedChunk("motion", 0, 0, 0, payload, "plugin_event")]
    async with open_graph(
        tmp_path, graph, ("reply",), params=script_params({"reply": [reply]})
    ) as (coordinator, identity, gates, log):
        outputs = coordinator.session_outputs(identity)
        await append(coordinator, identity, input_audio(0, 0, 600))
        published = await data_until_input_done(outputs, 0)
        assert [output.payload for output in published] == [payload]
        await outputs.aclose()
