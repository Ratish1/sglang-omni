# SPDX-License-Identifier: Apache-2.0
"""Turn-based realtime sessions for audio-chat pipelines without a session graph: the server's turn detector ends each user turn, and the reply to it is one completion request with the session's instructions, its history and the turn's audio."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import logging
import uuid
from dataclasses import dataclass, field

from sglang_omni.audio.semantic_vad import SemanticEOUModel
from sglang_omni.audio.turn_settings import SemanticVADConfig, VADConfig
from sglang_omni.audio.vad import (
    VAD_FRAME_SAMPLES,
    Emit,
    StreamingVAD,
    VADEvent,
    offsets_to_ms,
)
from sglang_omni.client import Client, GenerateRequest, Message, SamplingParams
from sglang_omni.client.audio import DEFAULT_SAMPLE_RATE
from sglang_omni.proto.streams import SESSION_UNIT_MS
from sglang_omni.serve.realtime.audio_buffer import RealtimeAudioBuffer
from sglang_omni.serve.realtime.events import TurnDetection, TurnDetectionType
from sglang_omni.serve.realtime.manager import RealtimeDeployment
from sglang_omni.serve.realtime.output import (
    AudioCommitted,
    AudioDelta,
    AudioFinished,
    InputTranscription,
    ItemTruncated,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    ResponseStatus,
    SpeechStarted,
    SpeechStopped,
    TextDelta,
    TextFinished,
    TurnFailure,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.turn_detector import TurnDetector, build_turn_detector
from sglang_omni.serve.realtime.types import (
    Capabilities,
    ContextLimitError,
    InteractionAdapter,
    OutputBudgetError,
    OutputSink,
    ProtocolError,
    RuntimeLimits,
    Unit,
    failure_code,
)

DEFAULT_INSTRUCTIONS = (
    "You are a helpful realtime voice assistant. Respond conversationally."
)
# The transcript must be verbatim whatever the session's instructions say.
TRANSCRIPTION_PROMPT = (
    "You are a speech-to-text engine. Transcribe the user's spoken audio "
    "verbatim into the same language they spoke. Output ONLY the transcript "
    "— no descriptions, no refusals, no explanations."
)
MAX_CANCELLED_ASSISTANT_ITEM_IDS = 64
# note (Tianyao Wu): 10 tokens a second over the 60 s audio buffer cap; speech is 3-5.
TRANSCRIPTION_MAX_NEW_TOKENS = 600
# note (ratish): a reply the model stopped at its token budget ends incomplete, as the session bridge ends one.
LENGTH_FINISH_REASON = "length"
DEFAULT_TEMPERATURE = 0.8
INPUT_SAMPLE_RATE_HZ = 16000

logger = logging.getLogger(__name__)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


@dataclass
class ConversationItem:
    role: str
    text: str
    item_id: str | None = None


@dataclass
class ResponseOutput:
    item_id: str
    text: str


@dataclass
class OpenResponse:
    """A response the client has seen start: what it wrote and which of its closing events left."""

    response_id: str
    item_id: str
    wants_audio: bool
    text_parts: list[str] = field(default_factory=list)
    saw_audio: bool = False
    text_done: bool = False
    audio_done: bool = False
    is_done: bool = False
    usage: dict[str, int | float | None] | None = None


def detector_config(value: TurnDetection | None) -> dict[str, str | float | int]:
    """The detector settings value resolves to under the defaults build_turn_detector applies, so restating a default is no change."""
    effective = value or TurnDetection()
    detection_type = effective.type.value
    if detection_type == TurnDetectionType.SEMANTIC_VAD.value:
        eagerness = str(
            effective.eagerness.value if effective.eagerness is not None else "medium"
        )
        if eagerness == "auto":
            eagerness = "medium"
        else:
            pass
        semantic_defaults = SemanticVADConfig.from_eagerness(eagerness)
        return {
            "type": detection_type,
            "eagerness": eagerness,
            "threshold": (
                semantic_defaults.speech_threshold
                if effective.threshold is None
                else effective.threshold
            ),
            "prefix_padding_ms": (
                semantic_defaults.prefix_padding_ms
                if effective.prefix_padding_ms is None
                else effective.prefix_padding_ms
            ),
        }
    else:
        vad_defaults = VADConfig()
        return {
            "type": detection_type,
            "threshold": (
                vad_defaults.threshold
                if effective.threshold is None
                else effective.threshold
            ),
            "prefix_padding_ms": (
                vad_defaults.prefix_padding_ms
                if effective.prefix_padding_ms is None
                else effective.prefix_padding_ms
            ),
            "silence_duration_ms": (
                vad_defaults.silence_duration_ms
                if effective.silence_duration_ms is None
                else effective.silence_duration_ms
            ),
        }


class CompletionTurnAdapter(InteractionAdapter):
    """One reply per user turn, one reply at a time.

    Per turn: the reply streams from a completion request over the session's
    history and the turn's audio; then a second request transcribes the turn
    for the history. A cancelled reply leaves no history; a truncate removes
    the whole reply from it. New speech cancels a reply with audio unless the
    session's turn detection sets interrupt_response to false.
    """

    def __init__(
        self,
        client: Client,
        *,
        model_name: str,
        smart_turn_model: SemanticEOUModel | None,
    ) -> None:
        self.client = client
        self.model_name = model_name
        self.smart_turn_model = smart_turn_model
        self.output_sink: OutputSink | None = None
        self.all_sent = asyncio.Event()
        self.session_id = ""
        self.instructions = DEFAULT_INSTRUCTIONS
        self.output_modalities: tuple[str, ...] = ("text",)
        self.temperature = DEFAULT_TEMPERATURE
        self.max_new_tokens: int | None = None
        self.turn_detection: TurnDetection | None = None
        self.vad: TurnDetector = StreamingVAD(VADConfig())
        # note (ratish): The detector reads in a thread, so a clear or a new detector waits until the audio before it is placed.
        self.input_lock = asyncio.Lock()
        self.audio_buffer = RealtimeAudioBuffer(
            source_sr=INPUT_SAMPLE_RATE_HZ, target_sr=INPUT_SAMPLE_RATE_HZ
        )
        self.vad_origin_samples = 0
        self.buffer_origin_samples = 0
        self.utterance_start_byte: int | None = None
        self.utterance_item_id: str | None = None
        self.conversation: list[ConversationItem] = []
        self.closed = False
        self.active_request_id: str | None = None
        self.active_task: asyncio.Task[None] | None = None
        self.active_response_task: asyncio.Task[ResponseOutput] | None = None
        self.active_response_request_id: str | None = None
        self.active_response_has_audio = False
        self.response_cancel_reason: str | None = None
        self.turn_cancel_requested = False
        self.cancelled_response_request_id: str | None = None
        self.cancelled_response_reason: str | None = None
        self.finalized_response_request_id: str | None = None
        self.response_state_lock = asyncio.Lock()
        self.active_response_abort_task: asyncio.Task[None] | None = None
        self.response_start_pending = False
        self.pending_response_cancel_reason: str | None = None
        self.pending_assistant_item_ids: set[str] = set()
        self.truncated_assistant_item_ids: set[str] = set()
        self.cancelled_assistant_item_ids: dict[str, None] = {}
        self.speech_idle = asyncio.Event()
        self.speech_idle.set()
        # The detector may end a turn while the pipeline still answers an earlier one, so turns wait here in order.
        self.response_queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self.queue_drainer: asyncio.Task[None] | None = None

    def set_all_sent(self, all_sent: asyncio.Event) -> None:
        self.all_sent = all_sent

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        self.session_id = session_id
        self.output_sink = emit
        await self.update(config)

    async def update(self, config: SessionConfiguration) -> bool:
        """Apply the negotiated settings; a turn detector that cannot be built rejects the update before any setting changes, and one that replaces another starts without the audio no turn took."""
        input_config = config.get("audio", {}).get("input", {})
        turn_detection_config = input_config.get("turn_detection")
        candidate = self.turn_detection
        replacement_vad: TurnDetector | None = None
        if "turn_detection" in input_config and turn_detection_config is None:
            raise ProtocolError(
                "not_applicable",
                "this session ends turns by its detector, and manual turns are not granted",
                "session.audio.input.turn_detection",
            )
        elif turn_detection_config is None:
            pass
        else:
            try:
                requested = TurnDetection.model_validate(dict(turn_detection_config))
                if detector_config(requested) != detector_config(self.turn_detection):
                    build = await asyncio.to_thread(
                        build_turn_detector,
                        requested.model_dump(exclude_none=True, mode="json"),
                        self.smart_turn_model,
                    )
                    candidate = TurnDetection.model_validate(build.effective_config)
                    if detector_config(candidate) != detector_config(
                        self.turn_detection
                    ):
                        replacement_vad = build.detector
                    else:
                        pass
                else:
                    candidate = requested
            except ValueError as exc:
                raise ProtocolError(
                    "invalid_request", str(exc), "session.audio.input.turn_detection"
                ) from exc
            except Exception as exc:
                asyncio.get_running_loop().call_exception_handler(
                    {
                        "message": "Realtime turn detector initialization failed",
                        "exception": exc,
                    }
                )
                raise ProtocolError(
                    "turn_detection_initialization_failed",
                    "The requested turn detector could not be initialized.",
                    "session.audio.input.turn_detection",
                ) from exc
        sampling = config.get("sglang", {}).get("sampling") or {}
        async with self.input_lock:
            # note (ratish): Nothing is awaited from here until the runtime grants the settings, so no reply starts under settings the client was not granted.
            self.instructions = config.get("instructions") or DEFAULT_INSTRUCTIONS
            self.output_modalities = tuple(config.get("output_modalities") or ("text",))
            self.temperature = sampling.get("temperature", DEFAULT_TEMPERATURE)
            self.max_new_tokens = sampling.get("max_new_tokens")
            has_dropped_audio = replacement_vad is not None and (
                not self.audio_buffer.is_empty() or self.utterance_item_id is not None
            )
            if replacement_vad is not None:
                self.drop_buffer_and_reset_vad()
                self.speech_idle.set()
                self.vad = replacement_vad
            else:
                pass
            self.turn_detection = candidate
        return has_dropped_audio

    async def process(self, unit: Unit) -> int:
        if unit.real_samples:
            async with self.input_lock:
                appended = self.audio_buffer.append_bytes(
                    unit.pcm[: unit.real_samples * 2]
                )
                emits = await asyncio.to_thread(
                    self.vad.process, self.audio_buffer.tail(appended)
                )
                for emit in emits:
                    await self.handle_vad_emit(emit)
                self.trim_idle_audio()
        else:
            pass
        if unit.eos:
            await self.end_input()
        else:
            pass
        return unit.real_samples

    async def end_input(self) -> None:
        """An utterance still open at the input's end is a turn, as if the detector heard its end; the last unit is done once every turn is answered, so the drain follows the answers."""
        if self.utterance_start_byte is not None:
            end_offset = (
                self.buffer_origin_samples
                + self.audio_buffer.num_samples
                - self.vad_origin_samples
            )
            await self.handle_vad_emit(Emit(VADEvent.SPEECH_STOPPED, end_offset))
        else:
            pass
        await self.response_queue.join()

    def trim_idle_audio(self) -> None:
        """While no utterance is open, keep only the audio a later one can start in: the detector's prefix padding and two frames it may not have read yet."""
        if self.utterance_start_byte is not None or not self.speech_idle.is_set():
            return
        else:
            pass
        prefix_padding_ms = int(
            detector_config(self.turn_detection)["prefix_padding_ms"]
        )
        keep_samples = (
            prefix_padding_ms * INPUT_SAMPLE_RATE_HZ // 1000 + 2 * VAD_FRAME_SAMPLES
        )
        drop_samples = self.audio_buffer.num_samples - keep_samples
        if drop_samples > 0:
            self.audio_buffer.drop_prefix(drop_samples * 2)
            self.buffer_origin_samples += drop_samples
        else:
            pass

    async def put(self, events: list[OutputEvent]) -> None:
        for event in events:
            await self.output_sink(event)

    async def send(self, event: OutputEvent) -> None:
        """Put an event of a turn and wait until it is sent, so a turn is made no faster than its client reads it and a cancel finds the reply open."""
        await self.output_sink(event)
        await self.all_sent.wait()

    def absolute_sample(self, sample_offset: int) -> int:
        return self.vad_origin_samples + sample_offset

    def sample_offset_to_buffer_byte(self, sample_offset: int) -> int:
        relative_samples = (
            self.absolute_sample(sample_offset) - self.buffer_origin_samples
        )
        return max(0, relative_samples * 2)

    async def handle_vad_emit(self, emit: Emit) -> None:
        timestamp_ms = offsets_to_ms(self.absolute_sample(emit.sample_offset))
        if emit.event_type == VADEvent.SPEECH_STARTED:
            self.speech_idle.clear()
            vad_byte = self.sample_offset_to_buffer_byte(emit.sample_offset)
            self.utterance_start_byte = min(vad_byte, self.audio_buffer.num_bytes)
            self.utterance_item_id = new_id("item")
            await self.put([SpeechStarted(self.utterance_item_id, timestamp_ms)])
            interrupt_response = (
                self.turn_detection is None
                or self.turn_detection.interrupt_response is not False
            )
            response_has_audio = self.active_response_has_audio or (
                self.response_start_pending and "audio" in self.output_modalities
            )
            if response_has_audio and interrupt_response:
                await self.cancel_active_response("interrupted")
            else:
                pass
        elif emit.event_type == VADEvent.SPEECH_STOPPED:
            await self.put(
                [SpeechStopped(self.utterance_item_id or new_id("item"), timestamp_ms)]
            )
            try:
                await self.commit_utterance(emit.sample_offset)
            finally:
                self.speech_idle.set()
        else:
            pass

    def drop_buffer_and_reset_vad(self) -> None:
        self.buffer_origin_samples += self.audio_buffer.num_samples
        self.vad_origin_samples = self.buffer_origin_samples
        self.audio_buffer.clear()
        self.utterance_start_byte = None
        self.utterance_item_id = None
        self.vad.reset()

    async def commit_utterance(self, end_sample_offset: int) -> None:
        if self.audio_buffer.is_empty():
            return
        else:
            pass
        start_byte = self.utterance_start_byte or 0
        end_byte = min(
            self.sample_offset_to_buffer_byte(end_sample_offset),
            self.audio_buffer.num_bytes,
        )
        if end_byte <= start_byte:
            return
        else:
            pass
        payload = self.audio_buffer.to_sliced_wav_data_uri(
            start_byte=start_byte, end_byte=end_byte
        )
        item_id = self.utterance_item_id or new_id("item")
        self.audio_buffer.drop_prefix(end_byte)
        self.buffer_origin_samples += end_byte // 2
        self.utterance_start_byte = None
        self.utterance_item_id = None
        await self.put([AudioCommitted(item_id)])
        self.response_queue.put_nowait((item_id, payload))
        if self.queue_drainer is None or self.queue_drainer.done():
            self.queue_drainer = asyncio.create_task(self.drain_queue())
        else:
            pass

    async def clear(self) -> int:
        """Drop the audio no turn took; it counted as consumed when processed, so none is discarded here."""
        async with self.input_lock:
            self.drop_buffer_and_reset_vad()
            self.speech_idle.set()
        return 0

    async def cancel(self) -> None:
        await self.cancel_active_response("client_cancelled")

    def remember_cancelled_assistant_item(self, item_id: str) -> None:
        self.cancelled_assistant_item_ids[item_id] = None
        if len(self.cancelled_assistant_item_ids) > MAX_CANCELLED_ASSISTANT_ITEM_IDS:
            del self.cancelled_assistant_item_ids[
                next(iter(self.cancelled_assistant_item_ids))
            ]
        else:
            pass

    async def truncate(self, item_id: str, audio_end_ms: float) -> None:
        """Take a reply out of the history and tell the client: one still streaming never enters it; a cancelled one is gone already; one it holds leaves it whole."""
        if item_id in self.pending_assistant_item_ids:
            self.truncated_assistant_item_ids.add(item_id)
        elif item_id in self.cancelled_assistant_item_ids:
            pass
        else:
            item_index = next(
                (
                    index
                    for index, item in enumerate(self.conversation)
                    if item.item_id == item_id and item.role == "assistant"
                ),
                None,
            )
            if item_index is None:
                raise ProtocolError(
                    "item_not_found",
                    f"assistant item {item_id!r} was not found",
                    "item_id",
                )
            else:
                del self.conversation[item_index]
        await self.put([ItemTruncated(item_id, audio_end_ms)])

    async def cancel_active_response(self, reason: str) -> None:
        async with self.response_state_lock:
            if self.response_start_pending:
                if self.pending_response_cancel_reason is None:
                    self.pending_response_cancel_reason = reason
                else:
                    pass
                return
            else:
                pass
            request_id = self.active_response_request_id
            if (
                request_id is None
                or self.finalized_response_request_id == request_id
                or self.cancelled_response_request_id == request_id
            ):
                return
            else:
                pass
            # Mark first so the chunks the pipeline already sent are dropped while the abort travels.
            self.cancelled_response_request_id = request_id
            self.cancelled_response_reason = reason
            self.response_cancel_reason = reason
            response_task = self.active_response_task
        if response_task is not None and not response_task.done():
            response_task.cancel()
        else:
            pass

        async def abort_request() -> None:
            try:
                await self.client.abort(request_id)
            except Exception as exc:
                asyncio.get_running_loop().call_exception_handler(
                    {"message": "Realtime response abort failed", "exception": exc}
                )

        abort_task = asyncio.create_task(abort_request())
        self.active_response_abort_task = abort_task
        abort_task.add_done_callback(self.clear_active_response_abort_task)

    def clear_active_response_abort_task(self, task: asyncio.Task[None]) -> None:
        if self.active_response_abort_task is task:
            self.active_response_abort_task = None
        else:
            pass

    async def drain_queue(self) -> None:
        while not self.closed:
            item_id, payload = await self.response_queue.get()
            try:
                await self.speech_idle.wait()
                if self.closed:
                    break
                else:
                    pass
                self.response_start_pending = True
                self.is_answering = True
                try:
                    self.active_task = asyncio.create_task(
                        self.run_turn(item_id, payload)
                    )
                    (outcome,) = await asyncio.gather(
                        self.active_task, return_exceptions=True
                    )
                    if isinstance(outcome, (ContextLimitError, OutputBudgetError)):
                        # note (ratish): The connection could not take the reply, so nothing can end it but the session's end.
                        await self.output_sink(
                            TurnFailure(
                                "server_error", failure_code(outcome), str(outcome)
                            )
                        )
                    else:
                        pass
                finally:
                    self.active_task = None
                    self.is_answering = False
                    self.response_start_pending = False
                    self.pending_response_cancel_reason = None
            finally:
                self.response_queue.task_done()

    async def run_turn(self, item_id: str, audio_payload: str) -> None:
        """The reply first, which the client hears; then the transcript, which fills the history."""
        self.turn_cancel_requested = False
        self.active_response_task = asyncio.create_task(
            self.run_response(audio_payload)
        )
        try:
            response_output = await self.active_response_task
        except asyncio.CancelledError:
            if self.response_cancel_reason is None or self.turn_cancel_requested:
                raise
            else:
                pass
            response_output = None
        finally:
            self.active_response_task = None
            self.response_cancel_reason = None
        abort_task = self.active_response_abort_task
        if abort_task is not None:
            await asyncio.shield(abort_task)
        else:
            pass
        try:
            transcript = await self.run_transcription(item_id, audio_payload)
            if transcript:
                self.conversation.append(
                    ConversationItem(role="user", text=transcript, item_id=item_id)
                )
            else:
                pass
            if (
                response_output is not None
                and response_output.text
                and response_output.item_id not in self.truncated_assistant_item_ids
            ):
                self.conversation.append(
                    ConversationItem(
                        role="assistant",
                        text=response_output.text,
                        item_id=response_output.item_id,
                    )
                )
            else:
                pass
        finally:
            if response_output is not None:
                self.pending_assistant_item_ids.discard(response_output.item_id)
                self.truncated_assistant_item_ids.discard(response_output.item_id)
            else:
                pass

    def finish_response(
        self,
        response: OpenResponse,
        *,
        include_audio: bool,
        status: ResponseStatus,
        reason: str,
        failure: TurnFailure | None = None,
    ) -> list[OutputEvent]:
        """The response's closing events not yet sent: its text, the end of its audio when it had any, why it failed, and its end."""
        if response.is_done:
            return []
        else:
            response.is_done = True
        text = "".join(response.text_parts)
        events: list[OutputEvent] = []
        if not response.text_done:
            response.text_done = True
            events.append(TextFinished(response.response_id, response.item_id, text))
        else:
            pass
        if include_audio and response.saw_audio and not response.audio_done:
            response.audio_done = True
            events.append(AudioFinished(response.response_id, response.item_id))
        else:
            pass
        if failure is not None:
            events.append(failure)
        else:
            pass
        events.append(
            ResponseFinished(
                response.response_id,
                response.item_id,
                text,
                include_audio,
                status,
                reason,
                response.usage,
            )
        )
        if response.wants_audio and status == "cancelled":
            self.remember_cancelled_assistant_item(response.item_id)
        else:
            pass
        return events

    async def claim_terminal(self, request_id: str) -> bool:
        async with self.response_state_lock:
            cancelled = self.cancelled_response_request_id == request_id
            self.finalized_response_request_id = request_id
            return cancelled

    async def run_response(self, audio_payload: str) -> ResponseOutput:
        response_request = self.build_response_request(audio_payload)
        wants_audio = "audio" in (response_request.output_modalities or [])
        response = OpenResponse(new_id("resp"), new_id("item"), wants_audio)
        request_id = f"rt-{self.session_id}-{uuid.uuid4().hex}"
        self.active_request_id = request_id
        self.active_response_request_id = request_id
        self.active_response_has_audio = wants_audio
        finish_reason = "stop"
        retain_for_history = False
        if wants_audio:
            self.pending_assistant_item_ids.add(response.item_id)
        else:
            pass
        try:
            await self.send(ResponseStarted(response.response_id))
            async with self.response_state_lock:
                self.response_start_pending = False
                reason = self.pending_response_cancel_reason
                self.pending_response_cancel_reason = None
                if reason is not None:
                    self.cancelled_response_request_id = request_id
                    self.cancelled_response_reason = reason
                else:
                    pass
            if reason is not None:
                await self.claim_terminal(request_id)
                await self.put(
                    self.finish_response(
                        response, include_audio=False, status="cancelled", reason=reason
                    )
                )
                return ResponseOutput(item_id=response.item_id, text="")
            else:
                pass
            async for chunk in self.client.completion_stream(
                response_request,
                request_id=request_id,
                audio_format="pcm" if wants_audio else "wav",
            ):
                if self.cancelled_response_request_id == request_id:
                    continue
                else:
                    pass
                if chunk.text and (chunk.modality == "text" or not response.text_parts):
                    response.text_parts.append(chunk.text)
                    await self.send(
                        TextDelta(response.response_id, response.item_id, chunk.text)
                    )
                else:
                    pass
                if wants_audio and chunk.modality == "audio" and chunk.audio_b64:
                    response.saw_audio = True
                    await self.send(
                        AudioDelta(
                            response.response_id,
                            response.item_id,
                            base64.b64decode(chunk.audio_b64),
                        )
                    )
                else:
                    pass
                if chunk.finish_reason is not None:
                    if chunk.modality == "text":
                        finish_reason = chunk.finish_reason
                    else:
                        pass
                    if chunk.usage is not None:
                        response.usage = dataclasses.asdict(chunk.usage)
                    else:
                        pass
                else:
                    pass
                if (
                    chunk.modality == "text"
                    and chunk.finish_reason is not None
                    and not response.text_done
                ):
                    response.text_done = True
                    await self.send(
                        TextFinished(
                            response.response_id,
                            response.item_id,
                            "".join(response.text_parts),
                        )
                    )
                elif (
                    wants_audio
                    and chunk.modality == "audio"
                    and chunk.finish_reason is not None
                    and response.saw_audio
                    and not response.audio_done
                ):
                    response.audio_done = True
                    await self.send(
                        AudioFinished(response.response_id, response.item_id)
                    )
                else:
                    pass
            response_text = "".join(response.text_parts)
            if await self.claim_terminal(request_id):
                await self.put(
                    self.finish_response(
                        response,
                        include_audio=wants_audio and response.saw_audio,
                        status="cancelled",
                        reason=self.cancelled_response_reason or "client_cancelled",
                    )
                )
                return ResponseOutput(item_id=response.item_id, text="")
            elif wants_audio and not response.saw_audio:
                await self.put(
                    self.finish_response(
                        response,
                        include_audio=False,
                        status="failed",
                        reason="audio_output_missing",
                        failure=TurnFailure(
                            "server_error",
                            "audio_output_missing",
                            "The configured pipeline completed without audio output.",
                            is_fatal=False,
                        ),
                    )
                )
                return ResponseOutput(item_id=response.item_id, text="")
            else:
                is_truncated = finish_reason == LENGTH_FINISH_REASON
                await self.put(
                    self.finish_response(
                        response,
                        include_audio=wants_audio,
                        status="incomplete" if is_truncated else "completed",
                        reason="max_output_tokens" if is_truncated else finish_reason,
                    )
                )
                retain_for_history = wants_audio
                return ResponseOutput(item_id=response.item_id, text=response_text)
        except asyncio.CancelledError:
            # note (ratish): A reply open at close is ended by the connection's buffer, from what the client was sent.
            if not response.is_done and not self.closed:
                await self.claim_terminal(request_id)
                await self.put(
                    self.finish_response(
                        response,
                        include_audio=wants_audio and response.saw_audio,
                        status="cancelled",
                        reason=self.cancelled_response_reason or "client_cancelled",
                    )
                )
            else:
                pass
            raise
        except Exception as exc:
            cancelled = await self.claim_terminal(request_id)
            if not cancelled:
                asyncio.get_running_loop().call_exception_handler(
                    {"message": "Realtime response generation failed", "exception": exc}
                )
            else:
                pass
            await self.put(
                self.finish_response(
                    response,
                    include_audio=wants_audio and response.saw_audio,
                    status="cancelled" if cancelled else "failed",
                    reason=(
                        (self.cancelled_response_reason or "client_cancelled")
                        if cancelled
                        else "error"
                    ),
                    failure=(
                        None
                        if cancelled
                        else TurnFailure(
                            "server_error",
                            "response_generation_failed",
                            "Realtime response generation failed.",
                            is_fatal=False,
                        )
                    ),
                )
            )
            return ResponseOutput(item_id=response.item_id, text="")
        finally:
            if wants_audio and not retain_for_history:
                self.pending_assistant_item_ids.discard(response.item_id)
                self.truncated_assistant_item_ids.discard(response.item_id)
            else:
                pass
            if self.active_request_id == request_id:
                self.active_request_id = None
            else:
                pass
            async with self.response_state_lock:
                if self.active_response_request_id == request_id:
                    self.active_response_request_id = None
                    self.active_response_has_audio = False
                else:
                    pass
                if self.cancelled_response_request_id == request_id:
                    self.cancelled_response_request_id = None
                    self.cancelled_response_reason = None
                else:
                    pass
                if self.finalized_response_request_id == request_id:
                    self.finalized_response_request_id = None
                else:
                    pass

    async def run_transcription(self, item_id: str, audio_payload: str) -> str:
        request_id = f"rt-{self.session_id}-{uuid.uuid4().hex}"
        self.active_request_id = request_id
        try:
            text_parts: list[str] = []
            async for chunk in self.client.completion_stream(
                self.build_transcription_request(audio_payload),
                request_id=request_id,
            ):
                if chunk.modality == "text" and chunk.text:
                    text_parts.append(chunk.text)
                    await self.send(InputTranscription(item_id, chunk.text, False))
                else:
                    pass
                if chunk.finish_reason is not None:
                    break
                else:
                    pass
            transcript = "".join(text_parts)
            await self.send(InputTranscription(item_id, transcript, True))
            return transcript
        finally:
            self.active_request_id = None

    def sampling(self) -> SamplingParams:
        return SamplingParams(
            temperature=self.temperature,
            top_p=1.0,
            max_new_tokens=self.max_new_tokens,
        )

    def build_response_request(self, audio_payload: str) -> GenerateRequest:
        """The session's instructions, its history and the turn's audio.

        The last user message anchors the audio as this turn's input; without
        it Qwen3-Omni takes the audio as background once any history exists
        and greets again on every turn.
        """
        messages = [Message(role="system", content=self.instructions)]
        for item in self.conversation:
            messages.append(Message(role=item.role, content=item.text))
        messages.append(
            Message(
                role="user",
                content="Listen to the spoken audio above and respond to it.",
            )
        )
        return GenerateRequest(
            model=self.model_name,
            messages=messages,
            sampling=self.sampling(),
            stream=True,
            output_modalities=(
                ["text", "audio"] if "audio" in self.output_modalities else ["text"]
            ),
            metadata={"audios": [audio_payload]},
        )

    def build_transcription_request(self, audio_payload: str) -> GenerateRequest:
        """The fixed verbatim prompt and the turn's audio, without history."""
        return GenerateRequest(
            model=self.model_name,
            messages=[
                Message(role="system", content=TRANSCRIPTION_PROMPT),
                Message(role="user", content="Transcribe the spoken audio."),
            ],
            sampling=dataclasses.replace(
                self.sampling(), max_new_tokens=TRANSCRIPTION_MAX_NEW_TOKENS
            ),
            stream=True,
            output_modalities=["text"],
            metadata={"audios": [audio_payload]},
        )

    async def cancel_and_abort(
        self, task: asyncio.Task[None] | None, request_id: str | None
    ) -> None:
        """Cancel the task, abort its pipeline request and absorb the task's end; gather keeps a normal cancel from raising here."""
        if task is None or task.done():
            return
        else:
            pass
        task.cancel()
        try:
            if request_id is not None:
                await self.client.abort(request_id)
            else:
                pass
        except Exception as exc:
            asyncio.get_running_loop().call_exception_handler(
                {
                    "message": "Realtime response abort failed",
                    "exception": exc,
                    "task": task,
                }
            )
        finally:
            await asyncio.gather(task, return_exceptions=True)

    async def close(self) -> None:
        self.closed = True
        self.turn_cancel_requested = True
        abort_task = self.active_response_abort_task
        await self.cancel_and_abort(self.active_task, self.active_request_id)
        if abort_task is not None:
            await asyncio.gather(abort_task, return_exceptions=True)
        else:
            pass
        await self.cancel_and_abort(self.queue_drainer, None)


def completion_turn_capabilities(
    *, supports_audio_output: bool, smart_turn_model: SemanticEOUModel | None
) -> Capabilities:
    output_modalities = ("text", "audio") if supports_audio_output else ("text",)
    return Capabilities(
        interaction="turn_based",
        input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
        # note (ratish): The pipeline's stream reports no rate; its chunks without one are taken as this rate, as the clients of the old wire did.
        output_sample_rate_hz=DEFAULT_SAMPLE_RATE,
        output_modalities=output_modalities,
        max_granted_modalities=len(output_modalities),
        turn_control=(
            (TurnDetectionType.SERVER_VAD.value, TurnDetectionType.SEMANTIC_VAD.value)
            if smart_turn_model is not None
            else (TurnDetectionType.SERVER_VAD.value,)
        ),
        native_unit_ms=SESSION_UNIT_MS,
        tail_policy="flush",
        sampling_parameters=("temperature", "max_new_tokens"),
        supports_instruction_updates=True,
        supports_sampling_updates=True,
        supports_truncate=True,
        supports_cancel=True,
    )


def load_smart_turn_or_none() -> SemanticEOUModel | None:
    """The Smart Turn model semantic VAD needs, or None, after a warning, when it cannot load; the sessions then offer server VAD only."""
    # note (ratish): Imported here, as the old route did, so a server without realtime never imports its feature extractor.
    from sglang_omni.audio.smart_turn import load_smart_turn

    try:
        return load_smart_turn()
    except Exception:
        logger.warning(
            "Smart Turn model could not be loaded; semantic VAD is unavailable",
            exc_info=True,
        )
        return None


def build_completion_turn_deployment(
    client: Client,
    *,
    model_name: str,
    supports_audio_output: bool,
    smart_turn_model: SemanticEOUModel | None,
    limits: RuntimeLimits,
) -> RealtimeDeployment:
    """The realtime deployment of a pipeline without a session graph: one completion request per user turn."""
    return RealtimeDeployment(
        capabilities=completion_turn_capabilities(
            supports_audio_output=supports_audio_output,
            smart_turn_model=smart_turn_model,
        ),
        adapter_factory=lambda: CompletionTurnAdapter(
            client, model_name=model_name, smart_turn_model=smart_turn_model
        ),
        limits=limits,
    )
