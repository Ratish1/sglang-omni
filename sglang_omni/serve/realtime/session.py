from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import uuid
from dataclasses import dataclass
from typing import Mapping, overload

from fastapi import WebSocket
from starlette.websockets import WebSocketState

from sglang_omni.audio.semantic_vad import SemanticEOUModel, SemanticVADConfig
from sglang_omni.audio.vad import Emit, StreamingVAD, VADConfig, VADEvent, offsets_to_ms
from sglang_omni.client import Client, GenerateRequest, Message, SamplingParams
from sglang_omni.serve.realtime.audio_buffer import RealtimeAudioBuffer
from sglang_omni.serve.realtime.events import (
    ClientEvent,
    ConversationItemTruncate,
    InputAudioBufferAppend,
    InputAudioBufferClear,
    ResponseCancel,
    SessionObject,
    SessionUpdate,
    TurnDetection,
    TurnDetectionType,
    make_event,
    parse_conversation_client_event,
)
from sglang_omni.serve.realtime.output import (
    OutputEvent,
    ResponseStatus,
    ResponseWriter,
)
from sglang_omni.serve.realtime.projection import project_output
from sglang_omni.serve.realtime.task_cleanup import close_websocket
from sglang_omni.serve.realtime.turn_detector import TurnDetector, build_turn_detector

DEFAULT_INSTRUCTIONS = (
    "You are a helpful realtime voice assistant. Respond conversationally."
)

# Hardcoded — transcription must be verbatim regardless of session instructions.
_TRANSCRIPTION_PROMPT = (
    "You are a speech-to-text engine. Transcribe the user's spoken audio "
    "verbatim into the same language they spoke. Output ONLY the transcript "
    "— no descriptions, no refusals, no explanations."
)

_MAX_CANCELLED_ASSISTANT_ITEM_IDS = 64

# note (Tianyao Wu): 10 tokens a second over the 60 s audio buffer cap; speech is 3-5.
TRANSCRIPTION_MAX_NEW_TOKENS = 600

HANDLERS: dict[type[ClientEvent], str] = {
    SessionUpdate: "handle_session_update",
    InputAudioBufferAppend: "handle_audio_append",
    InputAudioBufferClear: "handle_audio_clear",
    ResponseCancel: "handle_response_cancel",
    ConversationItemTruncate: "handle_conversation_item_truncate",
}

_UNSET = object()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


@dataclass
class ConversationItem:
    role: str  # "user" | "assistant"
    text: str
    item_id: str | None = None


@dataclass
class ResponseOutput:
    item_id: str
    text: str


class RealtimeSession:
    """Owns one WebSocket and one OpenAI-Realtime audio-in session.

    Per turn (VAD speech_stopped → auto-commit):
      1. run_response consumes the audio + prior conversation, streams
         response.* events to the client. User sees their reply fast.
      2. run_transcription re-consumes the audio with a verbatim-transcribe
         prompt, streams conversation.item.input_audio_transcription.* for
         history/UI/log.
      3. The transcript and completed assistant response are appended to
         self.conversation. Cancelled assistant output is omitted, and a
         client truncate event removes completed output interrupted in playback.
    """

    def __init__(
        self,
        websocket: WebSocket,
        *,
        client: Client,
        model_name: str,
        session_id: str | None = None,
        supports_audio_output: bool = False,
        smart_turn_model: SemanticEOUModel | None = None,
    ) -> None:
        self.websocket = websocket
        self.client = client
        self.model_name = model_name
        self.session_id = session_id or new_id("sess")
        self.supports_audio_output = supports_audio_output
        self.smart_turn_model = smart_turn_model

        turn_detection_capabilities = [TurnDetectionType.SERVER_VAD.value]
        if smart_turn_model is not None:
            turn_detection_capabilities.append(TurnDetectionType.SEMANTIC_VAD.value)
        else:
            pass

        self.session_object = SessionObject(
            id=self.session_id,
            model=model_name,
            capabilities={"turn_detection": turn_detection_capabilities},
            modalities=["text"],
            instructions=DEFAULT_INSTRUCTIONS,
            input_audio_format="pcm16",
        )

        self.audio_buffer = RealtimeAudioBuffer(source_sr=16000, target_sr=16000)
        self.conversation: list[ConversationItem] = []
        self.closed = False

        self.active_request_id: str | None = None
        self.active_task: asyncio.Task[None] | None = None
        self.active_response_task: asyncio.Task[ResponseOutput] | None = None
        # note (ratish): The open response; its writer's response_id is None once it has ended, by completion or by a cancel.
        self.response = ResponseWriter()
        self.active_response_request_id: str | None = None
        self.active_response_has_audio = False
        self.response_cancel_reason: str | None = None
        self.turn_cancel_requested = False
        self.active_response_abort_task: asyncio.Task[None] | None = None
        self.response_start_pending = False
        self.pending_response_cancel_reason: str | None = None
        self.pending_assistant_item_ids: set[str] = set()
        self.truncated_assistant_item_ids: set[str] = set()
        self.cancelled_assistant_item_ids: dict[str, None] = {}
        self.speech_idle = asyncio.Event()
        self.speech_idle.set()
        # VAD may emit speech_stopped while engine is still busy on an
        # earlier utterance — serialize via FIFO.
        self.response_queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self.queue_drainer: asyncio.Task[None] | None = None

        self.vad: TurnDetector = StreamingVAD(VADConfig())
        self.vad_origin_samples = 0
        self.buffer_origin_samples = 0
        self.utterance_start_byte: int | None = None
        self.utterance_item_id: str | None = None

    async def run(self) -> None:
        """Drive the WebSocket loop; websocket.disconnect arrives in-band."""
        await self.send(
            make_event(
                "session.created",
                session=self.session_object.model_dump(exclude_none=True),
            )
        )

        while not self.closed:
            message = await self.websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            else:
                pass
            if message["type"] != "websocket.receive":
                continue
            else:
                pass
            raw = message["text"]
            payload = json.loads(raw)
            assert isinstance(payload, dict), "Top-level payload must be a JSON object"
            await self.dispatch(payload)

    async def dispatch(self, payload: Mapping[str, object]) -> None:
        event = parse_conversation_client_event(payload)
        assert event is not None, f"Unsupported event type: {payload.get('type')!r}"
        method_name = HANDLERS[type(event)]
        await getattr(self, method_name)(event)

    async def handle_session_update(self, event: SessionUpdate) -> None:
        # Validate a candidate first so a rejected update never lands in live state.
        update = event.session.model_dump(
            exclude_none=True,
            exclude_unset=True,
            mode="json",
        )
        update.pop("capabilities", None)
        current = self.session_object.model_dump(mode="json")
        turn_detection_update = update.pop("turn_detection", _UNSET)
        try:
            if turn_detection_update is not _UNSET:
                current["turn_detection"] = self.merge_turn_detection(
                    current.get("turn_detection"),
                    turn_detection_update,
                )
            else:
                pass
            candidate = SessionObject.model_validate(current | update)
        except ValueError as exc:
            await self.send_error(
                "invalid_request_error",
                "invalid_turn_detection",
                str(exc),
            )
            return

        modalities = set(candidate.modalities)
        if modalities not in ({"text"}, {"text", "audio"}):
            await self.send_error(
                "invalid_request_error",
                "unsupported_modality",
                "modalities must be ['text'] or ['text', 'audio'].",
            )
            return
        else:
            pass
        audio_requested = "audio" in modalities
        if audio_requested and not self.supports_audio_output:
            await self.send_error(
                "invalid_request_error",
                "unsupported_modality",
                "Audio output is unavailable for this pipeline.",
            )
            return
        else:
            pass
        assert candidate.input_audio_format == "pcm16", "Only pcm16 is supported"
        if "output_audio_format" in update and candidate.output_audio_format != "pcm16":
            await self.send_error(
                "invalid_request_error",
                "unsupported_audio_format",
                "Only PCM16 output audio is supported.",
            )
            return
        else:
            pass

        replacement_vad: TurnDetector | None = None
        turn_detection_changed = (
            turn_detection_update is not _UNSET
            and self.detector_config(candidate.turn_detection)
            != self.detector_config(self.session_object.turn_detection)
        )
        if turn_detection_changed:
            try:
                assert candidate.turn_detection is not None
                build = await asyncio.to_thread(
                    build_turn_detector,
                    candidate.turn_detection.model_dump(
                        exclude_none=True,
                        mode="json",
                    ),
                    self.smart_turn_model,
                )
                candidate.turn_detection = TurnDetection.model_validate(
                    build.effective_config
                )
                if self.detector_config(
                    candidate.turn_detection
                ) != self.detector_config(self.session_object.turn_detection):
                    replacement_vad = build.detector
                else:
                    pass
            except ValueError as exc:
                await self.send_error(
                    "invalid_request_error",
                    "invalid_turn_detection",
                    str(exc),
                )
                return
            except Exception as exc:
                asyncio.get_running_loop().call_exception_handler(
                    {
                        "message": "Realtime turn detector initialization failed",
                        "exception": exc,
                    }
                )
                await self.send_error(
                    "server_error",
                    "turn_detection_initialization_failed",
                    "The requested turn detector could not be initialized.",
                )
                return
        else:
            pass

        had_pending_audio = (
            not self.audio_buffer.is_empty() or self.utterance_item_id is not None
        )
        if replacement_vad is not None:
            self.drop_buffer_and_reset_vad()
            self.speech_idle.set()
            self.vad = replacement_vad
        else:
            pass
        self.session_object = candidate
        if replacement_vad is not None and had_pending_audio:
            await self.send(make_event("input_audio_buffer.cleared"))
        else:
            pass
        await self.send(
            make_event(
                "session.updated",
                session=self.session_object.model_dump(exclude_none=True),
            )
        )

    @staticmethod
    def detector_config(value: TurnDetection | None) -> dict[str, str | float | int]:
        # Resolve against the same runtime defaults build_turn_detector applies,
        # so a client that merely restates the active default doesn't compare
        # as "changed" and trigger a needless detector rebuild/buffer clear.
        effective = value or TurnDetection()
        detection_type = effective.type.value
        if detection_type == TurnDetectionType.SEMANTIC_VAD.value:
            eagerness = str(
                effective.eagerness.value
                if effective.eagerness is not None
                else "medium"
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
            pass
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

    @staticmethod
    @overload
    def merge_turn_detection(current: None, update: None) -> None: ...

    @staticmethod
    @overload
    def merge_turn_detection(
        current: Mapping[str, object] | None,
        update: Mapping[str, object] | None,
    ) -> dict[str, object] | None: ...

    @staticmethod
    def merge_turn_detection(
        current: Mapping[str, object] | None,
        update: Mapping[str, object] | None,
    ) -> dict[str, object] | None:
        if update is None:
            return dict(current) if current is not None else None
        else:
            pass
        current_data = dict(current or {})
        update_data = dict(update)
        current_type = str(
            current_data.get("type") or TurnDetectionType.SERVER_VAD.value
        )
        requested_type = str(update_data.get("type") or current_type)
        merged: dict[str, object]
        if requested_type == current_type:
            merged = {**current_data, **update_data}
        else:
            shared = {}
            if (
                "interrupt_response" not in update_data
                and current_data.get("interrupt_response") is not None
            ):
                shared["interrupt_response"] = current_data["interrupt_response"]
            else:
                pass
            merged = {**shared, **update_data}
        if (
            requested_type == TurnDetectionType.SEMANTIC_VAD.value
            and merged.get("silence_duration_ms") is not None
        ):
            raise ValueError(
                "silence_duration_ms is only supported for server_vad; "
                "use semantic_vad eagerness instead"
            )
        else:
            pass
        if requested_type == TurnDetectionType.SEMANTIC_VAD.value:
            merged["type"] = requested_type
            merged["eagerness"] = merged.get("eagerness") or "medium"
            merged.pop("silence_duration_ms", None)
        else:
            pass
        return merged

    async def handle_audio_append(self, event: InputAudioBufferAppend) -> None:
        decoded_len = self.audio_buffer.append_b64(event.audio)
        new_bytes = self.audio_buffer.tail(decoded_len)
        emits = await asyncio.to_thread(self.vad.process, new_bytes)
        for emit in emits:
            await self.handle_vad_emit(emit)

    def absolute_sample(self, sample_offset: int) -> int:
        return self.vad_origin_samples + sample_offset

    def sample_offset_to_buffer_byte(self, sample_offset: int) -> int:
        rel_samples = self.absolute_sample(sample_offset) - self.buffer_origin_samples
        return max(0, rel_samples * 2)

    async def handle_vad_emit(self, emit: Emit) -> None:
        timestamp_ms = offsets_to_ms(self.absolute_sample(emit.sample_offset))
        if emit.event_type == VADEvent.SPEECH_STARTED:
            self.speech_idle.clear()
            vad_byte = self.sample_offset_to_buffer_byte(emit.sample_offset)
            self.utterance_start_byte = min(vad_byte, self.audio_buffer.num_bytes)
            self.utterance_item_id = new_id("item")
            await self.send(
                make_event(
                    "input_audio_buffer.speech_started",
                    audio_start_ms=timestamp_ms,
                    item_id=self.utterance_item_id,
                )
            )
            turn_detection = self.session_object.turn_detection
            interrupt_response = (
                turn_detection is None or turn_detection.interrupt_response is not False
            )
            response_has_audio = self.active_response_has_audio or (
                self.response_start_pending
                and "audio" in self.session_object.modalities
            )
            if response_has_audio and interrupt_response:
                await self.cancel_active_response("turn_detected")
            else:
                pass
        elif emit.event_type == VADEvent.SPEECH_STOPPED:
            await self.send(
                make_event(
                    "input_audio_buffer.speech_stopped",
                    audio_end_ms=timestamp_ms,
                    item_id=self.utterance_item_id or new_id("item"),
                )
            )
            try:
                await self.auto_commit_utterance(emit.sample_offset)
            finally:
                self.speech_idle.set()
        else:
            pass

    def drop_buffer_and_reset_vad(self) -> None:
        discarded = self.audio_buffer.num_samples
        self.buffer_origin_samples += discarded
        self.vad_origin_samples = self.buffer_origin_samples
        self.audio_buffer.clear()
        self.utterance_start_byte = None
        self.utterance_item_id = None
        self.vad.reset()

    def consume_committed_prefix(self, end_byte: int) -> None:
        self.audio_buffer.drop_prefix(end_byte)
        self.buffer_origin_samples += end_byte // 2
        self.utterance_start_byte = None
        self.utterance_item_id = None

    async def auto_commit_utterance(self, end_sample_offset: int) -> None:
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
        self.consume_committed_prefix(end_byte)

        await self.send(make_event("input_audio_buffer.committed", item_id=item_id))
        await self.response_queue.put((item_id, payload))
        if self.queue_drainer is None or self.queue_drainer.done():
            self.queue_drainer = asyncio.create_task(self.drain_queue())
        else:
            pass

    async def handle_audio_clear(self, event: InputAudioBufferClear) -> None:
        self.drop_buffer_and_reset_vad()
        self.speech_idle.set()
        await self.send(make_event("input_audio_buffer.cleared"))

    async def handle_response_cancel(self, event: ResponseCancel) -> None:
        await self.cancel_active_response("client_cancelled")

    def remember_cancelled_assistant_item(self, item_id: str) -> None:
        self.cancelled_assistant_item_ids[item_id] = None
        if len(self.cancelled_assistant_item_ids) > _MAX_CANCELLED_ASSISTANT_ITEM_IDS:
            oldest_item_id = next(iter(self.cancelled_assistant_item_ids))
            del self.cancelled_assistant_item_ids[oldest_item_id]
        else:
            pass

    async def handle_conversation_item_truncate(
        self, event: ConversationItemTruncate
    ) -> None:
        if event.content_index != 0:
            await self.send_error(
                "invalid_request_error",
                "invalid_content_index",
                "content_index must be 0.",
            )
            return
        else:
            pass

        if event.item_id in self.pending_assistant_item_ids:
            self.truncated_assistant_item_ids.add(event.item_id)
        elif event.item_id not in self.cancelled_assistant_item_ids:
            item_index = next(
                (
                    index
                    for index, item in enumerate(self.conversation)
                    if item.item_id == event.item_id and item.role == "assistant"
                ),
                None,
            )
            if item_index is None:
                await self.send_error(
                    "invalid_request_error",
                    "item_not_found",
                    f"Assistant item {event.item_id!r} was not found.",
                )
                return
            else:
                pass
            del self.conversation[item_index]
        else:
            pass

        await self.send(
            make_event(
                "conversation.item.truncated",
                item_id=event.item_id,
                content_index=event.content_index,
                audio_end_ms=event.audio_end_ms,
            )
        )

    async def cancel_active_response(self, reason: str) -> None:
        if self.response_start_pending:
            # note (ratish): The response is not created yet; it ends as cancelled once it is.
            self.pending_response_cancel_reason = (
                self.pending_response_cancel_reason or reason
            )
            return
        elif self.response.response_id is None:
            return
        else:
            request_id = self.active_response_request_id
            response_task = self.active_response_task
            self.response_cancel_reason = reason
        await self.finish_response("cancelled", reason)
        if response_task is not None and not response_task.done():
            response_task.cancel()
        else:
            pass

        async def abort_request() -> None:
            try:
                await self.client.abort(request_id)
            except Exception as exc:
                asyncio.get_running_loop().call_exception_handler(
                    {
                        "message": "Realtime response abort failed",
                        "exception": exc,
                    }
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
            await self.speech_idle.wait()
            if self.closed:
                break
            else:
                pass
            self.response_start_pending = True
            try:
                self.active_task = asyncio.create_task(self.run_turn(item_id, payload))
                await asyncio.gather(self.active_task, return_exceptions=True)
            finally:
                self.active_task = None
                self.response_start_pending = False
                self.pending_response_cancel_reason = None

    async def run_turn(self, item_id: str, audio_payload: str) -> None:
        """Pass 1: response (user-facing, streams fast).
        Pass 2: transcription (background, fills history).
        """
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

    async def run_response(self, audio_payload: str) -> ResponseOutput:
        """Stream the assistant response and end it once: completed, failed, or cancelled by whoever stopped it."""
        response_request = self.build_response_request(audio_payload)
        wants_audio = "audio" in (response_request.output_modalities or [])
        response_id, item_id = new_id("resp"), new_id("item")
        request_id = f"rt-{self.session_id}-{uuid.uuid4().hex}"
        self.active_request_id = request_id
        self.active_response_request_id = request_id
        self.active_response_has_audio = wants_audio
        writer = self.response
        finish_reason = "stop"
        usage: dict[str, int | float | None] | None = None
        retain_for_history = False
        if wants_audio:
            self.pending_assistant_item_ids.add(item_id)
        else:
            pass
        try:
            await self.send_output(writer.start(response_id, item_id))
            self.response_start_pending = False
            reason = self.pending_response_cancel_reason
            self.pending_response_cancel_reason = None
            if reason is not None:
                await self.finish_response("cancelled", reason)
                return ResponseOutput(item_id=item_id, text="")
            else:
                pass
            async for chunk in self.client.completion_stream(
                response_request,
                request_id=request_id,
                audio_format="pcm" if wants_audio else "wav",
            ):
                if writer.response_id != response_id:
                    # note (ratish): A cancel ended the response; what the engine still sends for it is not played.
                    continue
                else:
                    pass
                if chunk.text and (chunk.modality == "text" or not writer.text):
                    await self.send_output(writer.write_text(chunk.text))
                else:
                    pass
                if (
                    wants_audio
                    and chunk.modality == "audio"
                    and chunk.audio_b64
                    and writer.response_id == response_id
                ):
                    await self.send_output(
                        writer.write_audio(base64.b64decode(chunk.audio_b64))
                    )
                else:
                    pass
                if chunk.finish_reason is None:
                    pass
                else:
                    if chunk.modality == "text":
                        finish_reason = chunk.finish_reason
                    else:
                        pass
                    if chunk.usage is not None:
                        usage = dataclasses.asdict(chunk.usage)
                    else:
                        pass
            if writer.response_id != response_id:
                return ResponseOutput(item_id=item_id, text="")
            elif wants_audio and not writer.has_audio:
                await self.finish_response(
                    "failed",
                    "audio_output_missing",
                    usage=usage,
                    error=(
                        "server_error",
                        "audio_output_missing",
                        "The configured pipeline completed without audio output.",
                    ),
                )
                return ResponseOutput(item_id=item_id, text="")
            else:
                response_text = writer.text
                await self.finish_response("completed", finish_reason, usage=usage)
                retain_for_history = wants_audio
                return ResponseOutput(item_id=item_id, text=response_text)
        except Exception as exc:
            if writer.response_id == response_id:
                asyncio.get_running_loop().call_exception_handler(
                    {
                        "message": "Realtime response generation failed",
                        "exception": exc,
                    }
                )
                await self.finish_response(
                    "failed",
                    "error",
                    usage=usage,
                    error=(
                        "server_error",
                        "response_generation_failed",
                        "Realtime response generation failed.",
                    ),
                )
            else:
                pass
            return ResponseOutput(item_id=item_id, text="")
        finally:
            if wants_audio and not retain_for_history:
                self.pending_assistant_item_ids.discard(item_id)
                self.truncated_assistant_item_ids.discard(item_id)
            else:
                pass
            if self.active_request_id == request_id:
                self.active_request_id = None
            else:
                pass
            if self.active_response_request_id == request_id:
                self.active_response_request_id = None
                self.active_response_has_audio = False
            else:
                pass

    async def send_output(self, event: OutputEvent) -> None:
        await self.send(project_output(event, legacy_names=True))

    async def finish_response(
        self,
        status: ResponseStatus,
        reason: str,
        *,
        usage: dict[str, int | float | None] | None = None,
        error: tuple[str, str, str] | None = None,
    ) -> None:
        """End the open response: its text, its audio when it has any, the error it failed with, then its end; a response that has ended stays ended, so a completion and a cancel end it once between them."""
        if self.response.response_id is None:
            return
        else:
            item_id = self.response.item_id
        *parts, done = self.response.finish(status, reason)
        if self.active_response_has_audio and status == "cancelled":
            self.remember_cancelled_assistant_item(item_id)
        else:
            pass
        for part in parts:
            await self.send_output(part)
        if error is not None:
            await self.send_error(*error)
        else:
            pass
        await self.send_output(dataclasses.replace(done, usage=usage))

    async def run_transcription(self, item_id: str, audio_payload: str) -> str:
        request_id = f"rt-{self.session_id}-{uuid.uuid4().hex}"
        self.active_request_id = request_id
        try:
            text_acc: list[str] = []
            async for chunk in self.client.completion_stream(
                self.build_transcription_request(audio_payload),
                request_id=request_id,
            ):
                if chunk.modality == "text" and chunk.text:
                    text_acc.append(chunk.text)
                    await self.send(
                        make_event(
                            "conversation.item.input_audio_transcription.delta",
                            item_id=item_id,
                            content_index=0,
                            delta=chunk.text,
                        )
                    )
                else:
                    pass
                if chunk.finish_reason is not None:
                    break
                else:
                    pass

            transcript = "".join(text_acc)
            await self.send(
                make_event(
                    "conversation.item.input_audio_transcription.completed",
                    item_id=item_id,
                    content_index=0,
                    transcript=transcript,
                )
            )
            return transcript
        finally:
            self.active_request_id = None

    def sampling(self) -> SamplingParams:
        max_tokens = self.session_object.max_response_output_tokens
        return SamplingParams(
            temperature=self.session_object.temperature,
            top_p=1.0,
            max_new_tokens=max_tokens if isinstance(max_tokens, int) else None,
        )

    def build_response_request(self, audio_payload: str) -> GenerateRequest:
        """Response pass: session instructions + conversation history + current audio.

        A trailing user message anchors the audio as *this turn's* user input.
        Without it Qwen3-Omni treats audio as background context and ignores it
        once any prior conversation exists, falling back to greeting on every
        turn.
        """
        messages: list[Message] = [
            Message(
                role="system",
                content=self.session_object.instructions or DEFAULT_INSTRUCTIONS,
            )
        ]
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
            output_modalities=list(self.session_object.modalities),
            metadata={"audios": [audio_payload]},
        )

    def build_transcription_request(self, audio_payload: str) -> GenerateRequest:
        """Transcription pass: hardcoded verbatim prompt + current audio only."""
        return GenerateRequest(
            model=self.model_name,
            messages=[
                Message(role="system", content=_TRANSCRIPTION_PROMPT),
                Message(role="user", content="Transcribe the spoken audio."),
            ],
            sampling=dataclasses.replace(
                self.sampling(), max_new_tokens=TRANSCRIPTION_MAX_NEW_TOKENS
            ),
            stream=True,
            output_modalities=["text"],
            metadata={"audios": [audio_payload]},
        )

    async def send(self, event: dict[str, object]) -> None:
        if self.closed:
            return
        else:
            pass
        if self.websocket.application_state != WebSocketState.CONNECTED:
            return
        else:
            pass
        event.setdefault("event_id", new_id("evt"))
        await self.websocket.send_text(json.dumps(event))

    async def send_error(self, type_: str, code: str, message: str) -> None:
        await self.send(
            make_event(
                "error",
                error={"type": type_, "code": code, "message": message},
            )
        )

    async def cancel_and_abort(
        self, task: asyncio.Task[None] | None, request_id: str | None
    ) -> None:
        """Cancel the owning turn, abort its engine request, absorb the result.

        asyncio.gather(..., return_exceptions=True) is used instead of
        .exception() because the latter re-raises CancelledError on a
        cancelled task, turning a normal disconnect into a handler exception.
        """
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

    async def teardown(self) -> None:
        self.closed = True
        self.turn_cancel_requested = True
        abort_task = self.active_response_abort_task
        await self.cancel_and_abort(self.active_task, self.active_request_id)
        if abort_task is not None:
            await asyncio.gather(abort_task, return_exceptions=True)
        else:
            pass
        await self.cancel_and_abort(self.queue_drainer, None)
        await close_websocket(self.websocket)
