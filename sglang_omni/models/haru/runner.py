# SPDX-License-Identifier: Apache-2.0
"""Advance Haru one conversation frame over scheduler-owned hybrid state."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
import torch
from haru.audio import decode_audio, prepare_reference
from haru.models.loaders import load_tokenizer
from haru.models.vibevoice_codec import open_stream
from haru.prompt import Prompt, build_prompt
from haru.sampling import DryConfig, DryState, StreamDetokenizer, sample_token
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.haru.config import HaruSampling
from sglang_omni.models.haru.sglang_model import HaruSGLangModel
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    INTERRUPT,
    TURN_DONE,
    TURN_END_REASON,
    TURN_INTERRUPTED,
    VOICE_UNIT,
    ReplyTurn,
    control_type,
)
from sglang_omni.scheduling.session import ChunkEmitter
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.types import SchedulerOutput, SchedulerRequest
from sglang_omni.serve.realtime.types import MS_PER_SECOND, samples_to_ms

PCM16_SCALE = 32768.0


class CodecStream(Protocol):
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        pass

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        pass

    def reset(self) -> None:
        pass


# note (Haoling Pu): Haru's text runs ahead of its speech, so a reply ends on 2 s of quiet output audio, not on PAD tokens.
TURN_END_QUIET_FRAMES = 15
# note (Haoling Pu): Measured on Haru-4B: listening frames have RMS p99 13-24 and speech frames a median of 1,300 or more; every threshold from 75 to 400 ends the same replies.
QUIET_FRAME_RMS = 100


@dataclass(kw_only=True)
class HaruSessionState:
    sampling: HaruSampling
    prompt: Future[tuple[Prompt, torch.cuda.Event | None]]
    codec: CodecStream
    generator: torch.Generator
    detokenizer: StreamDetokenizer
    dry_state: DryState | None
    positions: int = 0
    frame_index: int = 0
    previous_token: torch.Tensor | None = None
    previous_latent: torch.Tensor | None = None
    # The stream never stops, so a reply opens with a frame and ends at a pause, at a cancel or with the input; turn numbers the latest one.
    turn: int = 0
    reply: ReplyTurn = field(default_factory=ReplyTurn)
    has_spoken: bool = False
    quiet_frames: int = 0
    emit: ChunkEmitter | None = None
    # Frame zero of a session that does not speak first, until the caller's first unit.
    first_frame: tuple[TimedChunk, ...] = ()

    def send_first_frame(self) -> None:
        for chunk in self.first_frame:
            self.emit(chunk)
        self.first_frame = ()

    def end_reply(
        self,
        emit: ChunkEmitter,
        t_ms: float,
        control: str = TURN_DONE,
        **fields: object,
    ) -> None:
        """End the open reply at t_ms; the next frame opens another, with a fresh count of quiet frames."""
        self.has_spoken = False
        self.quiet_frames = 0
        self.reply.end(emit, t_ms, self.frame_index, control, **fields)

    def voice_unit(
        self, text: str, pcm: bytes, t_start_ms: float, duration_ms: float
    ) -> TimedChunk:
        return TimedChunk(
            modality="audio",
            t_start_ms=t_start_ms,
            duration_ms=duration_ms,
            seq=self.frame_index,
            payload={"text": text, "pcm": pcm},
            format=VOICE_UNIT,
            turn=self.turn,
        )

    def voice_frame(
        self, text: str, pcm: np.ndarray, frame_duration_ms: float
    ) -> tuple[TimedChunk, ...]:
        """The chunks of the output frame at frame_index: the start of a reply when none is open, the frame's audio, then its words, and the end of the reply once the audio has been quiet for 2 s after speech."""
        t_start_ms = self.frame_index * frame_duration_ms
        frames: list[TimedChunk] = []
        if self.reply.turn is None:
            self.turn += 1
            self.reply.open(frames.append, self.turn, t_start_ms, self.frame_index)
        else:
            pass
        frames.append(self.voice_unit("", pcm.tobytes(), t_start_ms, frame_duration_ms))
        if text:
            # note (ratish): A client reads a voice unit's words before its audio, and Haru's words follow their frame's audio, so they are a unit of their own.
            frames.append(self.voice_unit(text, b"", t_start_ms, 0))
            self.has_spoken = True
            self.quiet_frames = 0
        elif (
            float(np.sqrt(np.mean(np.square(pcm.astype(np.float32)))))
            >= QUIET_FRAME_RMS
        ):
            self.quiet_frames = 0
        elif self.has_spoken:
            self.quiet_frames += 1
        else:
            pass
        if self.quiet_frames == TURN_END_QUIET_FRAMES:
            # note (Haoling Pu): The audio stream goes on in the next reply, so the pause reason tells a client to keep playing what it has buffered.
            self.end_reply(
                frames.append,
                t_start_ms + frame_duration_ms,
                **{TURN_END_REASON: "pause"},
            )
        else:
            pass
        return tuple(frames)


@dataclass(kw_only=True)
class HaruRequestData(SGLangARRequestData):
    state: HaruSessionState
    input_embeddings: torch.Tensor | None
    user_latent: torch.Tensor | None
    retained_positions: int
    ends_input: bool
    frames: tuple[TimedChunk, ...] = ()


class HaruModelRunner(ModelRunner):
    model: HaruSGLangModel

    def requested_capture_hidden_mode_prefill(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        return CaptureHiddenMode.LAST

    def requested_capture_hidden_mode_decode(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode:
        return CaptureHiddenMode.LAST

    def build_forward_batch(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[ForwardBatch | None, ScheduleBatch, bool] | None:
        schedule_batch = scheduler_output.batch_data
        if (
            schedule_batch is None
            or any(new_positions != 1 for new_positions in schedule_batch.extend_lens)
            or 0 in schedule_batch.prefix_lens
        ):
            return super().build_forward_batch(scheduler_output)
        else:
            # Note (Junnan Li): A live frame adds one position to a conversation's cache, which is a decode step, and SGLang replays decode steps from a CUDA graph. A prompt of one position stays an extend, since only an extend clears the recurrent state its conversation starts from.
            schedule_batch.forward_mode = ForwardMode.DECODE
            forward_batch, _, _ = super().build_forward_batch(scheduler_output)
            schedule_batch.forward_mode = ForwardMode.EXTEND
            return forward_batch, schedule_batch, True

    def before_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        haru_requests = [request.data for request in requests]
        assert all(
            isinstance(haru_request, HaruRequestData) for haru_request in haru_requests
        )
        frame_requests = [
            haru_request
            for haru_request in haru_requests
            if haru_request.user_latent is not None
        ]
        if frame_requests:
            frame_embeddings = self.model.embed(
                torch.stack(
                    [
                        haru_request.state.previous_token
                        for haru_request in frame_requests
                    ]
                ),
                torch.stack(
                    [
                        haru_request.state.previous_latent
                        for haru_request in frame_requests
                    ]
                ),
                torch.cat(
                    [haru_request.user_latent for haru_request in frame_requests]
                ),
            )
            for haru_request, embeddings in zip(
                frame_requests, frame_embeddings, strict=True
            ):
                haru_request.input_embeddings = embeddings
        else:
            pass
        for haru_request, retained_positions, new_positions in zip(
            haru_requests,
            schedule_batch.prefix_lens,
            schedule_batch.extend_lens,
            strict=True,
        ):
            # Note (wbn): Codec feedback and the recurrent cache must advance together.
            if (
                retained_positions != haru_request.retained_positions
                or new_positions != haru_request.input_embeddings.shape[0]
            ):
                raise RuntimeError(
                    "Haru input frames are out of sync with the LM cache"
                )
            else:
                pass
        input_embeddings = torch.cat(
            [haru_request.input_embeddings for haru_request in haru_requests]
        )
        if forward_batch.forward_mode.is_decode():
            self.model.frame_embeddings[: len(requests)] = input_embeddings
        else:
            attach_omni_prefill_inputs(
                forward_batch, OmniPrefillInputs(input_embeds=input_embeddings)
            )

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        logits_output = result.logits_output
        assert logits_output is not None
        logits_rows = logits_output.next_token_logits
        hidden_rows = logits_output.hidden_states
        assert logits_rows is not None and hidden_rows is not None
        model = self.model
        config = model.config
        frame_duration_ms = config.frame_samples * MS_PER_SECOND / config.sample_rate
        stream_ids = [config.pad_token_id, config.eop_token_id]
        banned_token_ids = sorted(set(stream_ids) | ({config.eos_token_id} - {None}))
        states = [request.data.state for request in requests]
        logits_rows = logits_rows.float()
        tokens = []
        noise = []
        for state, logits, stream_logits in zip(
            states,
            logits_rows,
            hidden_rows.float() @ model.stream_weight.T,
            strict=True,
        ):
            sampling = state.sampling
            if state.dry_state is not None:
                state.dry_state.apply(logits)
            else:
                pass
            logits[stream_ids] = stream_logits
            logits[config.eop_token_id] += sampling.eop_bias
            if state.previous_token is None and sampling.speak_first:
                logits[banned_token_ids] = -torch.inf
            else:
                pass
            tokens.append(
                sample_token(
                    logits.unsqueeze(0),
                    sampling.temperature,
                    sampling.top_k,
                    sampling.top_p,
                    state.generator,
                )
            )
            noise.append(
                torch.randn(
                    (1, config.latent_dim),
                    device=hidden_rows.device,
                    dtype=model.dtype,
                    generator=state.generator,
                )
            )
        latents = model.unscale_latents(
            model.head.sample(
                hidden_rows,
                torch.cat(noise),
                torch.tensor(
                    [state.sampling.guidance_scale for state in states],
                    device=hidden_rows.device,
                ),
            )
        )
        audio = torch.cat(
            [
                state.codec.decode(latent[None, None])
                for state, latent in zip(states, latents, strict=True)
            ]
        )
        pcm_rows = (
            (audio.float().clamp(-1.0, 1.0) * (PCM16_SCALE - 1))
            .round()
            .to(torch.int16)
            .cpu()
            .numpy()
            .astype("<i2", copy=False)
        )
        for request, state, token, latent, pcm in zip(
            requests, states, tokens, latents, pcm_rows, strict=True
        ):
            state.previous_token = token
            state.previous_latent = latent[None]
            token_id = int(token)
            if state.dry_state is not None:
                state.dry_state.update(token_id)
            else:
                pass
            request.data.frames = state.voice_frame(
                state.detokenizer.push(token_id), pcm, frame_duration_ms
            )
            state.frame_index += 1
        result.next_token_ids = torch.cat(tokens)


class HaruSessionAdapter(ARSessionAdapter):
    def __init__(
        self,
        runner: HaruModelRunner,
        *,
        model_path: str,
        context_length: int,
        codec_backend: Literal["torch", "triton", "auto"],
        max_sessions: int,
    ) -> None:
        self.model = runner.model
        self.tokenizer = load_tokenizer(model_path)
        self.context_length = context_length
        self.states: dict[SessionIdentity, HaruSessionState] = {}
        # Note (Junnan Li): A Triton codec stream captures its CUDA graphs on its first frame, and a capture on the scheduler thread holds back the frames of every open conversation.
        self.codec_streams: list[CodecStream] = [
            open_stream(self.model.codec, backend=codec_backend)
            for _ in range(max_sessions)
        ]
        silence = torch.zeros((1, self.model.config.frame_samples))
        # Note (Dayuxiaoshui): The scheduler event loop steps and resets codec streams under DynamicGradMode (torch.no_grad), so codec state tensors must not be allocated as inference tensors under torch.inference_mode.
        with torch.no_grad():
            for codec_stream in self.codec_streams:
                codec_stream.decode(codec_stream.encode(silence))
                codec_stream.reset()
        # Note (Junnan Li): A conversation's prompt is built on this thread from the moment it opens, so the scheduler thread keeps stepping the open conversations meanwhile.
        self.prompt_builder = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="haru-prompt"
        )

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        config = self.model.config
        sampling = HaruSampling.model_validate(
            {
                name: request.params[name]
                for name in HaruSampling.model_fields
                if name in request.params
            }
        )
        instructions = request.params.get("instructions", "")
        reference_wav = request.params.get("reference_audio")
        if not isinstance(instructions, str):
            raise ValueError("Haru instructions must be a string")
        elif reference_wav is not None and not isinstance(reference_wav, bytes):
            raise ValueError("Haru reference audio must be WAV bytes")
        else:
            pass
        generator = torch.Generator(device=self.model.device)
        if sampling.seed is None:
            generator.seed()
        else:
            generator.manual_seed(sampling.seed)
        silent_ids = {config.pad_token_id, config.eop_token_id}
        banned_token_ids = silent_ids | ({config.eos_token_id} - {None})
        device_module = torch.get_device_module(self.model.device)

        @torch.no_grad()
        def prepare_prompt() -> tuple[Prompt, torch.cuda.Event | None]:
            reference = (
                torch.from_numpy(
                    prepare_reference(
                        decode_audio(reference_wav, config.sample_rate),
                        sample_rate=config.sample_rate,
                    )
                )
                if reference_wav is not None
                else None
            )
            prompt = build_prompt(
                config,
                self.model.codec,
                self.tokenizer,
                instructions,
                reference,
                sampling.speak_first,
                generator,
            )
            # Note (Junnan Li): This thread only enqueues the work that fills the prompt, and the scheduler's stream waits for this event before it reads the prompt.
            return (
                prompt,
                device_module.current_stream(self.model.device).record_event(),
            )

        self.states[session_identity] = HaruSessionState(
            sampling=sampling,
            prompt=self.prompt_builder.submit(prepare_prompt),
            # Note (Junnan Li): The realtime route admits max_sessions connections and holds a connection's place until this stage has closed its session, so a stream is free for every session that opens.
            codec=self.codec_streams.pop(),
            generator=generator,
            detokenizer=StreamDetokenizer(self.tokenizer, silent_ids),
            dry_state=DryState(DryConfig(), banned_token_ids) if sampling.dry else None,
        )

    def close(self, session_identity: SessionIdentity) -> None:
        state = self.states.pop(session_identity, None)
        if state is not None:
            state.codec.reset()
            self.codec_streams.append(state.codec)
        else:
            pass

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        self.states[session_identity].emit = emit

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        """A cancel ends the open reply after the frames made so far; the model has no stop, so its next frame opens another. While frame zero waits for the caller, the client has no reply to end."""
        if (
            control_type(event) == INTERRUPT
            and not self.states[session_identity].first_frame
        ):
            self.end_reply(
                session_identity,
                self.states[session_identity].emit,
                TURN_INTERRUPTED,
                **{TURN_END_REASON: "cancelled"},
            )
        else:
            pass

    def finish_input(
        self, session_identity: SessionIdentity, payload: StagePayload
    ) -> StagePayload:
        self.states[session_identity].send_first_frame()
        self.end_reply(session_identity, self.states[session_identity].emit)
        return payload

    def end_reply(
        self,
        session_identity: SessionIdentity,
        emit: ChunkEmitter,
        control: str = TURN_DONE,
        **fields: object,
    ) -> None:
        """End the open reply after the frames made so far."""
        state = self.states[session_identity]
        config = self.model.config
        t_ms = samples_to_ms(
            state.frame_index * config.frame_samples, config.sample_rate
        )
        state.end_reply(emit, t_ms, control, **fields)

    @torch.no_grad()
    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> HaruRequestData:
        model = self.model
        config = model.config
        state = self.states[session_identity]
        if state.positions == 0:
            if chunk.payload:
                raise ValueError("Haru needs to prefill before the first caller frame")
            else:
                pass
            prompt, prompt_ready = state.prompt.result()
            torch.get_device_module(model.device).current_stream(
                model.device
            ).wait_event(prompt_ready)
            input_ids = prompt.tokens.tolist()
            input_embeddings = model.embed(
                prompt.tokens.unsqueeze(0),
                prompt.model_latents.unsqueeze(0),
                prompt.user_latents.unsqueeze(0),
                prompt.model_mask.unsqueeze(0),
                prompt.user_mask.unsqueeze(0),
            )[0]
            user_latent = None
            new_positions = input_embeddings.shape[0]
        else:
            assert (
                state.previous_token is not None and state.previous_latent is not None
            )
            state.send_first_frame()
            pcm = chunk.payload
            frame_bytes = config.frame_samples * 2
            if not isinstance(pcm, bytes) or len(pcm) != frame_bytes:
                raise ValueError(
                    f"Haru needs an input frame of {frame_bytes} PCM16 bytes"
                )
            else:
                pass
            waveform = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()
            waveform = waveform.unsqueeze(0) / PCM16_SCALE
            user_latent = model.codec.sample(
                state.codec.encode(waveform), state.generator
            ).float()
            input_ids = []
            input_embeddings = None
            new_positions = 1
        retained_positions = state.positions
        positions = retained_positions + new_positions
        if positions + 1 > self.context_length - 1:
            raise ContextExhaustedError(
                f"{ContextExhaustedError.CODE}: Haru reached its context length; start a new session"
            )
        else:
            pass
        state.positions = positions
        sampling_params = SamplingParams(
            max_new_tokens=1, temperature=0.0, ignore_eos=True
        )
        sampling_params.normalize(tokenizer=None)
        native_request = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=input_ids,
            sampling_params=sampling_params,
            vocab_size=int(config.lm["vocab_size"]),
        )
        return HaruRequestData(
            req=native_request,
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            stage_payload=payload,
            max_new_tokens=1,
            temperature=0.0,
            state=state,
            input_embeddings=input_embeddings,
            user_latent=user_latent,
            retained_positions=retained_positions,
            ends_input=chunk.eos,
        )

    def result(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> StagePayload:
        return request_data.stage_payload

    def flush(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> Iterable[TimedChunk]:
        assert isinstance(request_data, HaruRequestData)
        assert request_data.frames
        state = self.states[session_identity]
        if state.frame_index == 1 and not state.sampling.speak_first:
            state.first_frame = request_data.frames
            return ()
        elif request_data.ends_input:
            frames = list(request_data.frames)
            self.end_reply(session_identity, frames.append)
            return frames
        else:
            return request_data.frames
