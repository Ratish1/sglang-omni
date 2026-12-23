# SPDX-License-Identifier: Apache-2.0
"""A task the model hands off reaches the client as a function call, which the client runs while the reply goes on."""

import json

import pytest

from sglang_omni.serve.realtime.output import (
    AudioDelta,
    FunctionCallFinished,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.projection import project_output
from tests.unit_test.minicpm_o.test_realtime_session_params import (
    VoiceCoordinator,
    interrupt_of_turn_1,
    open_adapter,
    run_unit,
    voice,
)

TASK = "weather in Nanjing"
OTHER_TASK = "book a table for two"
PCM = b"\x00\x00"


def spoken(text: str, pcm: bytes, **fields: object) -> dict[str, object]:
    return {**voice(pcm, **fields), "text": text}


def call(
    response: int, index: int, call_serial: int, task: str
) -> FunctionCallFinished:
    return FunctionCallFinished(
        f"session-response-{response}",
        item_id=f"session-response-{response}-function-call-{index}",
        output_index=index,
        call_id=f"session-call-{call_serial}",
        name="delegate",
        arguments=json.dumps({"task": task}),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("units", "expected"),
    [
        (
            [(1, voice(b"", delegates=(TASK,)))],
            [ResponseStarted("session-response-0"), call(0, 1, 0, TASK)],
        ),
        (
            [
                (1, spoken("Sure.", PCM, delegates=(TASK,))),
                (1, voice(b"", delegates=(OTHER_TASK, TASK))),
            ],
            [
                ResponseStarted("session-response-0"),
                TextDelta("session-response-0", "session-response-0-message", "Sure."),
                AudioDelta("session-response-0", "session-response-0-message", PCM),
                call(0, 1, 0, TASK),
                call(0, 2, 1, OTHER_TASK),
                call(0, 3, 2, TASK),
            ],
        ),
        (
            [
                (1, voice(b"", delegates=(TASK,), end_of_turn=True)),
                (2, voice(b"", delegates=(OTHER_TASK,))),
            ],
            [
                ResponseStarted("session-response-0"),
                call(0, 1, 0, TASK),
                TextFinished("session-response-0", "session-response-0-message", ""),
                ResponseFinished(
                    "session-response-0",
                    "session-response-0-message",
                    "",
                    False,
                    "completed",
                    "stop",
                ),
                ResponseStarted("session-response-1"),
                call(1, 1, 1, OTHER_TASK),
            ],
        ),
    ],
    ids=[
        "a_silent_unit_still_opens_a_reply_for_its_call",
        "a_spoken_unit_calls_after_its_words_and_each_task_is_its_own_call",
        "a_later_reply_numbers_its_calls_on_from_the_session",
    ],
)
async def test_each_task_the_model_hands_off_reaches_the_client_once_as_a_call(
    units: list[tuple[int, dict[str, object]]], expected: list[OutputEvent]
) -> None:
    """The model wrote a task inside a reply, or in a unit with nothing to say, and the client never got a call to run it."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)

    for input_seq, (turn, payload) in enumerate(units):
        await run_unit(adapter, coordinator, input_seq, turn, payload)
    await adapter.close()

    assert events == expected


@pytest.mark.asyncio
async def test_a_stop_keeps_the_unit_whose_call_the_client_received_and_calls_no_later_task() -> (
    None
):
    """The client stopped the reply after it got a call from a unit with no speech, and the thinker forgot the task the client was running; or the thinker forgot what came after the stop, and the client still ran the task written there, or missed its number in the ids of later calls."""
    coordinator = VoiceCoordinator()
    adapter, events = await open_adapter(coordinator)
    await run_unit(adapter, coordinator, 0, 1, spoken("Sure.", PCM))
    await run_unit(adapter, coordinator, 1, 1, voice(b"", delegates=(TASK,)))

    await adapter.cancel()
    await run_unit(
        adapter,
        coordinator,
        2,
        1,
        voice(b"", delegates=(OTHER_TASK,), end_of_turn=True),
    )
    await run_unit(adapter, coordinator, 3, 2, voice(b"", delegates=(OTHER_TASK,)))
    await adapter.close()

    assert coordinator.controlled == [interrupt_of_turn_1(1)]
    assert [event for event in events if isinstance(event, FunctionCallFinished)] == [
        call(0, 1, 0, TASK),
        call(1, 1, 1, OTHER_TASK),
    ]


def test_a_call_reaches_the_wire_as_its_finished_arguments() -> None:
    """A client watching for function calls never saw the call the model made."""
    assert project_output(call(0, 1, 0, TASK)) == dict(
        type="response.function_call_arguments.done",
        response_id="session-response-0",
        item_id="session-response-0-function-call-1",
        output_index=1,
        call_id="session-call-0",
        name="delegate",
        arguments=json.dumps({"task": TASK}),
    )
