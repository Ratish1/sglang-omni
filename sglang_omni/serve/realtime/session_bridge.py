# SPDX-License-Identifier: Apache-2.0
"""Realtime interaction over a Session described by its published ports."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from functools import partial

import numpy as np

from sglang_omni.admission import ContextExhaustedError, SessionCapacityExhaustedError
from sglang_omni.client.client import Client
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    DEFAULT_IDLE_TIMEOUT_S,
    ChunkPayload,
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import (
    AUDIO,
    AUDIO_DROPPED,
    COMMIT,
    CONFIGURE,
    CONFIGURED,
    CONTROL,
    IMAGE,
    IMAGE_FRAME,
    INTERRUPT,
    PCM16,
    PCM16_STEREO,
    PCM_F32,
    REPLY_HEARD,
    REPLY_PROGRESS,
    REPLY_SCREEN,
    REPLY_TRUNCATED,
    RESUME_OUTPUT,
    RUNNING_TEXT,
    SESSION_CONTROL,
    SPEECH_ERROR,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TEXT,
    TEXT_DELTA,
    TRANSCRIPT,
    TRANSCRIPT_FORMAT,
    TRUNCATE,
    TURN_DONE,
    TURN_EMPTY,
    TURN_END_REASON,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    VOICE_UNIT,
    YIELD_OUTPUT,
    ImagePort,
    SessionPorts,
    control_type,
)
from sglang_omni.serve.realtime.constants import CLOSE_REASON_INTERNAL
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    InputTranscription,
    OutputEvent,
    PlaybackControl,
    PlaybackControlCommand,
    PluginChunk,
    ReplyFormat,
    ResponseFinished,
    ResponseHeard,
    ResponseProgress,
    ResponseScreen,
    ResponseStatus,
    ResponseWriter,
    SpeechStarted,
    SpeechStopped,
    TurnFailure,
    UnitRead,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import (
    DEFAULT_SAMPLE_RATE_HZ,
    Capabilities,
    InteractionAdapter,
    OutputEnded,
    ProtocolError,
    RuntimeLimits,
    Unit,
    failure_code,
    samples_to_ms,
)

logger = logging.getLogger(__name__)

PCM16_SCALE = 32768
RUNTIME_IDLE_TIMEOUT_PERIODS = 2


def pipeline_limits_with_idle_backup(
    pipeline_limits: SessionLimits, runtime_limits: RuntimeLimits
) -> SessionLimits:
    # note (Haiyang Luo): Leave time for runtime idle checks and native cleanup.
    pipeline_idle_timeout_seconds = max(
        DEFAULT_IDLE_TIMEOUT_S,
        pipeline_limits.idle_timeout_s,
        RUNTIME_IDLE_TIMEOUT_PERIODS * runtime_limits.idle_timeout_s
        + runtime_limits.cleanup_timeout_s
        + pipeline_limits.operation_timeout_s,
    )
    return replace(pipeline_limits, idle_timeout_s=pipeline_idle_timeout_seconds)


def pcm_f32_of(pcm16: bytes) -> bytes:
    return (np.frombuffer(pcm16, dtype="<i2").astype("<f4") / PCM16_SCALE).tobytes()


def pcm16_of(pcm_f32: bytes) -> bytes:
    samples = np.clip(np.frombuffer(pcm_f32, dtype="<f4"), -1.0, 1.0)
    return (samples * (PCM16_SCALE - 1)).astype("<i2").tobytes()


INPUT_ENCODERS: dict[str, Callable[[bytes], bytes]] = {
    PCM16: bytes,
    PCM16_STEREO: bytes,
    PCM_F32: pcm_f32_of,
}
OUTPUT_DECODERS: dict[str, Callable[[bytes], bytes]] = {
    PCM16: bytes,
    PCM16_STEREO: bytes,
    PCM_F32: pcm16_of,
}


def capabilities_of(
    ports: SessionPorts, *, supports_priority_output_control: bool = False
) -> Capabilities:
    output_modalities = ("text", "audio") if ports.output is not None else ("text",)
    return Capabilities(
        interaction="turn_based",
        input_sample_rate_hz=ports.audio_input.sample_rate_hz,
        output_sample_rate_hz=(
            ports.output.sample_rate_hz
            if ports.output is not None
            else DEFAULT_SAMPLE_RATE_HZ
        ),
        output_modalities=output_modalities,
        max_granted_modalities=len(output_modalities),
        turn_control=(*ports.turn_detection_types, None),
        native_unit_ms=ports.unit_ms,
        tail_policy="flush",
        input_modalities=ports.input_modalities,
        sampling_parameters=ports.sampling_parameters,
        supports_instruction_updates="instructions" in ports.hot_settings,
        supports_sampling_updates="sampling" in ports.hot_settings,
        supports_truncate=TRUNCATE in ports.controls,
        supports_cancel=INTERRUPT in ports.controls,
        supports_priority_output_control=supports_priority_output_control,
        supports_client_commit=COMMIT in ports.controls,
        skips_screen_blocks=ports.skips_screen_blocks,
        plugin_output_ports=ports.plugin_output,
        avatar_settings=tuple(
            sorted(
                {
                    setting
                    for port in ports.plugin_output
                    for setting in port.params.get("avatar_settings", [])
                }
            )
        ),
    )


def session_params(config: SessionConfiguration) -> dict[str, object]:
    """Realtime settings under their standard names; unset settings are absent, and an explicit null turn_detection selects manual turns."""
    audio_input = config.get("audio", {}).get("input", {})
    sampling = config.get("sglang", {}).get("sampling")
    settings = {
        "instructions": config.get("instructions"),
        "sampling": dict(sampling) if sampling is not None else None,
    }
    params = {name: value for name, value in settings.items() if value is not None}
    if "turn_detection" in audio_input:
        turn_detection = audio_input["turn_detection"]
        params["turn_detection"] = (
            dict(turn_detection) if turn_detection is not None else None
        )
    else:
        pass
    avatar = config.get("sglang", {}).get("avatar")
    if avatar is None:
        pass
    elif "image" in avatar:
        image = avatar["image"]
        params["avatar"] = {
            **avatar,
            "image": {"media_type": image.media_type, "data": image.data},
        }
    else:
        params["avatar"] = dict(avatar)
    return params


class SessionBridge(InteractionAdapter):
    def __init__(
        self,
        client: Client,
        ports: SessionPorts,
        *,
        limits: SessionLimits | None = None,
        request_builder: Callable[[SessionConfiguration], OmniRequest] | None = None,
        reply_format: ReplyFormat = ReplyFormat(),
    ) -> None:
        if ports.audio_input.format not in INPUT_ENCODERS or (
            ports.output is not None and ports.output.format not in OUTPUT_DECODERS
        ):
            raise ValueError("bridged audio must be pcm16 or pcm_f32le")
        elif any(
            isinstance(port, ImagePort) and port.format != IMAGE_FRAME
            for port in ports.input
        ):
            raise ValueError(f"bridged images must be {IMAGE_FRAME}")
        else:
            pass
        self.client = client
        self.ports = ports
        self.request_builder = request_builder
        self.reply_format = reply_format
        self.limits = limits or SessionLimits()
        self.cleanup_timeout_s = self.limits.operation_timeout_s
        self.client_output_bytes: int | None = None
        self.encode_input = INPUT_ENCODERS[ports.audio_input.format]
        self.projections: dict[
            tuple[str, str | None], Callable[[OutputChunk], list[OutputEvent]]
        ] = {
            (TRANSCRIPT, TRANSCRIPT_FORMAT): self.on_transcript,
            (TEXT, TEXT_DELTA): self.on_text_delta,
            (TEXT, RUNNING_TEXT): self.on_running_text,
            (AUDIO, VOICE_UNIT): self.on_voice_unit,
            (CONTROL, SESSION_CONTROL): self.on_control,
        }
        self.input_format = ports.audio_input.format
        if ports.output is not None:
            self.projections[(AUDIO, ports.output.format)] = self.on_audio
            self.decode_output = OUTPUT_DECODERS[ports.output.format]
        else:
            pass
        if ports.output is not None and ports.output.format == PCM16:
            # Note (Junnan Li): A format without channels is mono; a PCM16 session may negotiate two, in or out.
            self.projections[(AUDIO, PCM16_STEREO)] = self.on_audio
        else:
            pass
        for port in ports.plugin_output:
            self.projections[(port.modality, port.format)] = self.on_plugin_chunk
        self.controls: dict[str, Callable[[OutputChunk], list[OutputEvent]]] = {
            SPEECH_STARTED: self.on_speech_started,
            SPEECH_STOPPED: self.on_speech_stopped,
            TURN_QUEUED: self.on_turn_queued,
            TURN_STARTED: self.on_turn_started,
            TURN_DONE: self.on_turn_done,
            TURN_EMPTY: self.on_turn_empty,
            TURN_INTERRUPTED: self.on_turn_interrupted,
            CONFIGURED: self.on_configured,
            REPLY_PROGRESS: self.on_progress,
            REPLY_HEARD: self.on_heard,
            REPLY_SCREEN: self.on_screen,
            YIELD_OUTPUT: partial(self.on_playback_notice, "yield_output"),
            RESUME_OUTPUT: partial(self.on_playback_notice, "resume_output"),
            INTERRUPT: partial(self.on_playback_notice, "interrupt"),
        }
        self.session_identity: SessionIdentity | None = None
        self.params: dict[str, object] = {}
        self.append_lock = asyncio.Lock()
        self.next_input_sequence = 0
        self.input_end_ms = 0.0
        self.input_done: asyncio.Future[None] | None = None
        # note (ratish): The units whose input_done the reader has not reached, by the seq of their audio; an image or a control has a seq of its own.
        self.units: dict[int, Unit] = {}
        # The session's next output as the Client hands it over, the events projected from it that the sender has not taken, and the wake the sender waits on.
        self.take_session_output: Callable[[], OutputChunk | None] | None = None
        self.ready_outputs: deque[tuple[OutputEvent, Unit | None]] = deque()
        self.wake: asyncio.Event | None = None
        self.reader_error: Exception | None = None
        self.is_closing = False
        self.user_count = 0
        self.user_item_id: str | None = None
        self.is_user_item_open = False
        self.turn_count = 0
        self.response = ResponseWriter(reply_format)
        self.response_turn: int | None = None
        # note (Haoling Pu): a truncate still cuts the last ended response until the next reply starts.
        self.ended_response: tuple[int | None, str, str, ResponseStatus] | None = None
        # note (luojiaxuan): The turn of every reply item, so a client truncate reaches the reply it names.
        self.item_turns: dict[str, int | None] = {}
        # Note (Junnan Li): Each turn's response id, and the turns whose reply was cancelled, for plugin media that trails its reply's audio past the reply's end.
        self.turn_responses: dict[int | None, str] = {}
        self.cancelled_turns: set[int | None] = set()
        # note (ratish): The turns whose reply the Session stopped for the client; their progress and screen reports are not sent.
        self.stopped_turns: set[int | None] = set()

    def set_limits(self, runtime_limits: RuntimeLimits) -> None:
        self.cleanup_timeout_s = runtime_limits.cleanup_timeout_s
        self.limits = pipeline_limits_with_idle_backup(self.limits, runtime_limits)
        self.client_output_bytes = runtime_limits.max_output_bytes

    async def open(
        self, session_id: str, config: SessionConfiguration, wake: asyncio.Event
    ) -> None:
        negotiated_rate = config["audio"]["input"]["format"]["rate"]
        if negotiated_rate != self.ports.audio_input.sample_rate_hz:
            raise ValueError(
                f"session input sample rate {self.ports.audio_input.sample_rate_hz} "
                f"differs from negotiated rate {negotiated_rate}"
            )
        else:
            pass
        if config["audio"]["input"]["format"].get("channels", 1) == 2:
            self.input_format = PCM16_STEREO
        else:
            pass
        self.params = session_params(config)
        self.session_identity = await self.client.open_session(
            (
                OmniRequest(None, params=self.params)
                if self.request_builder is None
                else self.request_builder(config)
            ),
            limits=self.limits,
            session_id=session_id,
            notifies_output_control=config.get("sglang", {}).get(
                "priority_output_control", False
            ),
            client_output_bytes=self.client_output_bytes,
            output_wake=wake,
            observer=self,
        )
        self.wake = wake
        self.take_session_output = self.client.session_output_taker(
            self.session_identity
        )

    async def append_chunk(self, chunk: TimedChunk, unit: Unit | None = None) -> None:
        """Append the next input; a unit's audio carries the unit's readiness for the profiler and the future the unit's process waits on."""
        assert self.session_identity is not None
        ready = unit.ready_observation if unit is not None else None
        await self.client.append_session(
            self.session_identity,
            chunk,
            ready_timestamp_ns=ready.timestamp_ns if ready is not None else None,
            ready_run_id=ready.run_id if ready is not None else None,
            done=self.input_done if unit is not None else None,
        )
        self.next_input_sequence += 1

    async def process(self, unit: Unit) -> int:
        if self.reader_error is not None:
            raise self.reader_error
        else:
            pass
        rate = self.ports.audio_input.sample_rate_hz
        t_ms = samples_to_ms(unit.start_sample, rate)
        # note (ratish): The Session adds the duration back to the start, and a duration taken from the unit's own samples rounds apart from the next unit's start.
        duration_ms = samples_to_ms(unit.start_sample + unit.real_samples, rate) - t_ms
        self.input_done = asyncio.get_running_loop().create_future()
        try:
            async with self.append_lock:
                # note (ratish): A native unit is one input, so its camera frames ride in its chunk; a graph's nodes read each frame as an input of its own.
                payload: ChunkPayload = self.encode_input(unit.pcm)
                if self.ports.answers_units and unit.images:
                    payload = {"pcm": payload, "images": list(unit.images)}
                else:
                    pass
                for image in () if self.ports.answers_units else unit.images:
                    await self.append_chunk(
                        TimedChunk(
                            IMAGE,
                            t_ms,
                            0,
                            self.next_input_sequence,
                            image,
                            format=IMAGE_FRAME,
                        )
                    )
                self.units[self.next_input_sequence] = unit
                # note (ratish): The unit goes as the runtime cut it: a padded tail keeps its padding and its real duration.
                await self.append_chunk(
                    TimedChunk(
                        AUDIO,
                        t_ms,
                        duration_ms,
                        self.next_input_sequence,
                        payload,
                        format=self.input_format,
                        eos=unit.eos,
                    ),
                    unit,
                )
                self.input_end_ms = t_ms + duration_ms
            await self.input_done
            return unit.real_samples
        finally:
            self.input_done = None

    async def append_control(
        self, control: dict[str, object], *, turn: int | None = None
    ) -> None:
        async with self.append_lock:
            await self.append_chunk(
                TimedChunk(
                    CONTROL,
                    self.input_end_ms,
                    0,
                    self.next_input_sequence,
                    control,
                    format=SESSION_CONTROL,
                    turn=turn,
                )
            )

    async def cancel(self) -> None:
        assert self.session_identity is not None
        if self.response.response_id is not None:
            # note (ratish): The open reply's plugin chunks the Session still holds are dropped from here on, as main dropped them from its queue for the socket.
            self.cancelled_turns.add(self.response_turn)
        else:
            pass
        await self.client.control_session(
            self.session_identity,
            TimedChunk(
                CONTROL,
                self.input_end_ms,
                0,
                0,
                {"type": INTERRUPT},
                format=SESSION_CONTROL,
            ),
            # note (ratish): A native model answers every unit, so a stop follows the unit in flight.
            should_preempt=not self.ports.answers_units,
        )

    async def truncate(self, item_id: str, audio_end_ms: float) -> None:
        if item_id in self.item_turns:
            await self.append_control(
                {"type": TRUNCATE, "t_ms": audio_end_ms},
                turn=self.item_turns[item_id],
            )
        else:
            raise ProtocolError(
                "item_not_found", f"assistant item {item_id!r} was not found", "item_id"
            )

    async def commit(self) -> None:
        await self.append_control({"type": COMMIT})

    async def update(self, config: SessionConfiguration) -> bool:
        params = session_params(config)
        changed = {
            name: params.get(name)
            for name in sorted(self.ports.hot_settings)
            if (name in params, params.get(name))
            != (name in self.params, self.params.get(name))
        }
        if changed:
            await self.append_control({"type": CONFIGURE, **changed})
        else:
            pass
        self.params = params
        return False

    def on_release(self, output: OutputChunk) -> list[OutputChunk]:
        """An output of the session, as it is released and before it waits for the client; returns what goes out in its place. The end of a stopped reply also drops the reply's audio the sender has taken and not sent, as the Session drops what it still holds."""
        if (
            control_type(output) == TURN_INTERRUPTED
            and output.turn == self.response_turn
        ):
            self.ready_outputs = deque(
                ready
                for ready in self.ready_outputs
                if not isinstance(ready[0], AudioDelta)
            )
        else:
            pass
        return [output]

    def on_end(self) -> None:
        self.has_ended = True

    def take_output(self) -> tuple[OutputEvent, Unit | None] | None:
        """The session's next output as the event the client reads, with the unit it answers; the connection's sender takes the next only after it sent the last, so the Session's queue is the one in front of the client."""
        while not self.ready_outputs:
            assert self.take_session_output is not None
            if self.reader_error is None:
                pass
            elif self.is_closing:
                raise OutputEnded
            else:
                return None
            try:
                output = self.take_session_output()
                if output is None:
                    return None
                elif output.kind != "input_done":
                    unit = (
                        self.units.get(output.input_seq)
                        if self.ports.answers_units
                        else None
                    )
                    # note (ratish): A plugin chunk keeps its node's own input-timeline stamps, so it goes out without a unit's fields.
                    self.ready_outputs.extend(
                        (event, None if isinstance(event, PluginChunk) else unit)
                        for event in self.project(output)
                    )
                elif (unit := self.units.pop(output.input_seq, None)) is not None:
                    self.ready_outputs.append((UnitRead(), unit))
                else:
                    pass
            except Exception as exc:
                if self.is_closing:
                    raise OutputEnded from exc
                elif ContextExhaustedError.matches(exc):
                    code = ContextExhaustedError.CODE
                elif SessionCapacityExhaustedError.matches(exc):
                    code = SessionCapacityExhaustedError.CODE
                else:
                    code = failure_code(exc)
                if code == CLOSE_REASON_INTERNAL:
                    logger.exception("Session bridge output failed")
                else:
                    pass
                self.reader_error = exc
                if self.input_done is not None and not self.input_done.done():
                    self.input_done.set_exception(exc)
                    return None
                else:
                    return TurnFailure("server_error", code, str(exc)), None
        return self.ready_outputs.popleft()

    def project(self, output: OutputChunk) -> list[OutputEvent]:
        projection = self.projections.get((output.modality, output.format))
        if projection is None:
            raise ValueError(
                f"unsupported session output {output.modality}/{output.format}"
            )
        else:
            return projection(output)

    def on_playback_notice(
        self, command: PlaybackControlCommand, output: OutputChunk
    ) -> list[OutputEvent]:
        """The Session paused, resumed or stopped what the client hears of a reply; a turn without a response has nothing to tell."""
        response_id = self.turn_responses.get(output.turn)
        if response_id is None:
            return []
        elif command == "interrupt":
            self.stopped_turns.add(output.turn)
        else:
            pass
        return [PlaybackControl(response_id, command)]

    def on_plugin_chunk(self, output: OutputChunk) -> list[OutputEvent]:
        """A chunk of a format the protocol does not interpret goes out as it is, with the response id of its turn's reply, or none; a cancelled reply's chunks are dropped."""
        if not output.payload and output.eos:
            # Note (Junnan Li): An empty eos chunk only ends its stream, which sglang.output_chunk cannot carry.
            return []
        elif output.turn is None:
            return [PluginChunk.from_output(output, None)]
        elif output.turn in self.cancelled_turns:
            return []
        else:
            return [
                PluginChunk.from_output(output, self.turn_responses.get(output.turn))
            ]

    def on_control(self, output: OutputChunk) -> list[OutputEvent]:
        projection = self.controls.get(output.payload["type"])
        if projection is None:
            raise ValueError(f"unsupported session control {output.payload['type']}")
        else:
            return projection(output)

    def new_user_item(self) -> str:
        self.user_item_id = f"item_user_{self.user_count}"
        self.user_count += 1
        self.is_user_item_open = True
        return self.user_item_id

    def start_response(self, output: OutputChunk) -> list[OutputEvent]:
        """Open the reply output belongs to, when none is open, under the ids reply_format gives it."""
        if self.response.response_id is not None:
            return []
        else:
            turn = output.turn
            fields = {
                "session": output.session_identity.id,
                "open": output.session_identity.open_index,
                "reply": self.turn_count,
                "unit": output.input_seq,
            }
            response_id = self.reply_format.response_id.format(**fields)
            item_id = self.reply_format.item_id.format(response=response_id, **fields)
            self.response_turn = turn
            self.item_turns[item_id] = turn
            self.turn_responses[turn] = response_id
            self.turn_count += 1
            return [self.response.start(response_id, item_id)]

    def on_transcript(self, output: OutputChunk) -> list[OutputEvent]:
        payload = output.payload
        item_id = (
            self.user_item_id
            if self.user_item_id is not None and self.is_user_item_open
            else self.new_user_item()
        )
        self.is_user_item_open = not payload["is_final"]
        return [InputTranscription(item_id, payload["text"], payload["is_final"])]

    def on_text_delta(self, output: OutputChunk) -> list[OutputEvent]:
        events = self.start_response(output)
        events.append(self.response.write_text(output.payload["text"]))
        return events

    def on_running_text(self, output: OutputChunk) -> list[OutputEvent]:
        """A streaming recognizer's text is one response for its whole input: every chunk adds its new text, and the response closes with the recognizer's whole text."""
        events = self.start_response(output)
        if output.payload["text"]:
            events.append(self.response.write_text(output.payload["text"]))
        else:
            pass
        self.response.text = output.payload["full_text"]
        return events

    def on_voice_unit(self, output: OutputChunk) -> list[OutputEvent]:
        """What a native model says in one unit: its words, then their audio; a silent unit says nothing."""
        text, pcm = output.payload["text"], output.payload["pcm"]
        events = self.start_response(output) if text or pcm else []
        if text:
            events.append(self.response.write_text(text))
        else:
            pass
        if pcm:
            events.append(self.response.write_audio(pcm))
        else:
            pass
        return events

    def on_audio(self, output: OutputChunk) -> list[OutputEvent]:
        events = self.start_response(output)
        events.append(self.response.write_audio(self.decode_output(output.payload)))
        return events

    def report_target(
        self, turn: int | None, *, allow_completed: bool
    ) -> tuple[str, str] | None:
        if turn != self.response_turn or turn in self.stopped_turns:
            return None
        elif self.response.response_id is not None:
            return self.response.response_id, self.response.item_id
        elif (
            allow_completed
            and self.ended_response is not None
            and turn == self.ended_response[0]
            and self.ended_response[3] == "completed"
        ):
            _, response_id, item_id, _ = self.ended_response
            return response_id, item_id
        else:
            return None

    def on_progress(self, output: OutputChunk) -> list[OutputEvent]:
        aligned = output.payload.get("aligned", False)
        target = self.report_target(output.turn, allow_completed=aligned)
        if target is not None:
            return [
                ResponseProgress(
                    *target,
                    output.payload["text_end"],
                    output.payload["audio_ms"],
                    aligned=aligned,
                )
            ]
        else:
            return []

    def on_heard(self, output: OutputChunk) -> list[OutputEvent]:
        if self.ended_response is not None and output.turn == self.ended_response[0]:
            _, response_id, item_id, _ = self.ended_response
            return [ResponseHeard(response_id, item_id, output.payload["text_end"])]
        else:
            return []

    def on_screen(self, output: OutputChunk) -> list[OutputEvent]:
        target = self.report_target(output.turn, allow_completed=True)
        if target is not None:
            return [ResponseScreen(*target, output.payload["text"])]
        else:
            return []

    def on_speech_started(self, output: OutputChunk) -> list[OutputEvent]:
        return [SpeechStarted(self.new_user_item(), output.payload["t_ms"])]

    def on_speech_stopped(self, output: OutputChunk) -> list[OutputEvent]:
        item_id = (
            self.user_item_id if self.user_item_id is not None else self.new_user_item()
        )
        return [SpeechStopped(item_id, output.payload["t_ms"])]

    def on_turn_queued(self, output: OutputChunk) -> list[OutputEvent]:
        return []

    def on_turn_started(self, output: OutputChunk) -> list[OutputEvent]:
        self.ended_response = None
        return self.start_response(output)

    def finish_response(
        self, status: ResponseStatus, reason: str, output: OutputChunk
    ) -> list[OutputEvent]:
        if output.turn is not None:
            known_response = self.turn_responses.get(output.turn)
            if known_response is not None and (
                self.response.response_id != known_response
                or self.response_turn != output.turn
            ):
                return []
            elif (
                self.response.response_id is not None
                and self.response_turn != output.turn
            ):
                return []
            else:
                pass
        else:
            pass
        events = self.start_response(output)
        if output.payload.get(AUDIO_DROPPED) is True:
            self.response.has_audio = True
        else:
            pass
        ids = (self.response.response_id, self.response.item_id)
        events.extend(self.response.finish(status, reason))
        self.ended_response = (self.response_turn, *ids, status)
        if status == "cancelled":
            self.cancelled_turns.add(self.response_turn)
        else:
            pass
        return events

    def on_turn_done(self, output: OutputChunk) -> list[OutputEvent]:
        """A speech whose speech service failed has failed and a reply the talker stopped at its token budget is incomplete; any other reply completed."""
        if output.payload.get(SPEECH_ERROR) is not None:
            return self.finish_response("failed", "speech_error", output)
        elif output.payload.get(REPLY_TRUNCATED) is True:
            return self.finish_response(
                "incomplete",
                output.payload.get(TURN_END_REASON, "max_output_tokens"),
                output,
            )
        else:
            return self.finish_response(
                "completed", output.payload.get(TURN_END_REASON, "stop"), output
            )

    def on_turn_interrupted(self, output: OutputChunk) -> list[OutputEvent]:
        return self.finish_response(
            "cancelled", output.payload.get(TURN_END_REASON, "interrupted"), output
        )

    def on_turn_empty(self, output: OutputChunk) -> list[OutputEvent]:
        events = self.start_response(output)
        events.append(
            ResponseFinished(
                self.response.response_id,
                self.response.item_id,
                "",
                False,
                "completed",
                "empty_turn",
            )
        )
        self.response.response_id = None
        return events

    def on_configured(self, output: OutputChunk) -> list[OutputEvent]:
        return []

    async def close(self) -> None:
        self.is_closing = True
        try:
            if self.session_identity is not None:
                await self.client.close_session(self.session_identity)
            else:
                pass
        finally:
            if self.wake is not None:
                # A reader waiting for output learns of the close.
                self.wake.set()
            else:
                pass
