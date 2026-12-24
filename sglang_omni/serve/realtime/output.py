"""Transport independent outputs from realtime interaction adapters."""

import json
from dataclasses import dataclass
from typing import Literal

from sglang_omni.proto.session import ChunkPayload, OutputChunk

ResponseStatus = Literal["completed", "cancelled", "failed", "incomplete"]


@dataclass(frozen=True)
class ResponseEvent:
    response_id: str


@dataclass(frozen=True)
class ResponseStarted(ResponseEvent):
    pass


PlaybackControlCommand = Literal["yield_output", "resume_output", "interrupt"]


@dataclass(frozen=True)
class PlaybackControl(ResponseEvent):
    command: PlaybackControlCommand


@dataclass(frozen=True)
class TextDelta(ResponseEvent):
    item_id: str
    text: str


@dataclass(frozen=True)
class TextFinished(ResponseEvent):
    item_id: str
    text: str


@dataclass(frozen=True)
class AudioDelta(ResponseEvent):
    item_id: str
    pcm: bytes


@dataclass(frozen=True)
class ResponseProgress(ResponseEvent):
    """The reply text's first text_end characters have audio, ending audio_ms after the reply's first sample."""

    item_id: str
    text_end: int
    audio_ms: float
    aligned: bool = False


@dataclass(frozen=True)
class ResponseHeard(ResponseEvent):
    """After the client's truncate, the history keeps the ended reply's first text_end characters; it follows the response's end."""

    item_id: str
    text_end: int


@dataclass(frozen=True)
class ResponseScreen(ResponseEvent):
    item_id: str
    text: str


@dataclass(frozen=True)
class AudioFinished(ResponseEvent):
    item_id: str


@dataclass(frozen=True)
class FunctionCallFinished(ResponseEvent):
    """The response asks the client to run the function name with the JSON arguments and to answer under call_id; the response goes on while the call runs."""

    item_id: str
    output_index: int
    call_id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ResponseFinished(ResponseEvent):
    item_id: str
    text: str
    has_audio: bool
    status: ResponseStatus
    reason: str
    usage: dict[str, int | float | None] | None = None


@dataclass(frozen=True)
class TurnFailure:
    """An error of the adapter: a fatal one closes the session, any other is told to the client and the session goes on."""

    error_type: str
    code: str
    message: str
    is_fatal: bool = True


@dataclass(frozen=True)
class SpeechStarted:
    """Turn-based adapters report where the detector placed the utterance start."""

    item_id: str
    audio_start_ms: float


@dataclass(frozen=True)
class SpeechStopped:
    item_id: str
    audio_end_ms: float


@dataclass(frozen=True)
class AudioCommitted:
    """An utterance became the user's turn; one whose end the detector heard without any audio left to answer does not."""

    item_id: str


@dataclass(frozen=True)
class ItemTruncated:
    """The history no longer holds a reply item past the audio the client played."""

    item_id: str
    audio_end_ms: float


@dataclass(frozen=True)
class PluginChunk:
    """A published chunk of a plugin format, one the realtime protocol does not interpret, sent as the Session produced it."""

    response_id: str | None
    modality: str
    format: str
    t_start_ms: float
    duration_ms: float
    payload: ChunkPayload

    @classmethod
    def from_output(cls, output: OutputChunk, response_id: str | None) -> "PluginChunk":
        return cls(
            response_id=response_id,
            modality=output.modality,
            format=output.format,
            t_start_ms=output.t_start_ms,
            duration_ms=output.duration_ms,
            payload=output.payload,
        )


@dataclass(frozen=True)
class InputTranscription:
    """Transcript of the user's utterance item; is_final closes the item."""

    item_id: str
    text: str
    is_final: bool


OutputEvent = (
    ResponseStarted
    | PlaybackControl
    | TextDelta
    | TextFinished
    | AudioDelta
    | ResponseProgress
    | ResponseHeard
    | ResponseScreen
    | AudioFinished
    | FunctionCallFinished
    | ResponseFinished
    | TurnFailure
    | SpeechStarted
    | SpeechStopped
    | AudioCommitted
    | ItemTruncated
    | PluginChunk
    | InputTranscription
)


@dataclass(frozen=True)
class ReplyFormat:
    """How a producer's replies read on the wire. response_id and item_id are the formats of a reply's response id and of its message item id: {session} and {open} are the Session's id and open index, {reply} counts the session's replies from 0, {unit} is the input the reply's first output answers, and {response}, for the item id, is the response id. has_text says the replies have words, so a reply closes its text; has_audio says a reply has an audio part even when it wrote no audio."""

    response_id: str = "resp_{reply}"
    item_id: str = "item_{reply}"
    has_text: bool = True
    has_audio: bool = False


class ResponseWriter:
    """The response a producer has open: its ids, the text and audio written so far, and the events that close it."""

    def __init__(self, reply_format: ReplyFormat = ReplyFormat()) -> None:
        self.reply_format = reply_format
        self.response_id: str | None = None
        self.item_id = ""
        self.text = ""
        self.has_audio = reply_format.has_audio
        self.call_count = 0

    def start(self, response_id: str, item_id: str) -> ResponseStarted:
        self.response_id = response_id
        self.item_id = item_id
        self.text = ""
        self.has_audio = self.reply_format.has_audio
        self.call_count = 0
        return ResponseStarted(response_id)

    def write_text(self, text: str) -> TextDelta:
        self.text += text
        return TextDelta(self.response_id, self.item_id, text)

    def write_audio(self, pcm: bytes) -> AudioDelta:
        self.has_audio = True
        return AudioDelta(self.response_id, self.item_id, pcm)

    def write_call(
        self, call_id: str, name: str, arguments: dict[str, object]
    ) -> FunctionCallFinished:
        # note (cuzmi): The message is the response's first output item and its calls follow it.
        self.call_count += 1
        return FunctionCallFinished(
            self.response_id,
            item_id=f"{self.response_id}-function-call-{self.call_count}",
            output_index=self.call_count,
            call_id=call_id,
            name=name,
            arguments=json.dumps(arguments),
        )

    def finish(self, status: ResponseStatus, reason: str) -> list[OutputEvent]:
        """Close the response: its whole text when its producer has words, the end of its audio when it has any, and its end with status and reason."""
        events: list[OutputEvent] = []
        if self.reply_format.has_text:
            events.append(TextFinished(self.response_id, self.item_id, self.text))
        else:
            pass
        if self.has_audio:
            events.append(AudioFinished(self.response_id, self.item_id))
        else:
            pass
        events.append(
            ResponseFinished(
                self.response_id,
                self.item_id,
                self.text,
                self.has_audio,
                status,
                reason,
            )
        )
        self.response_id = None
        return events
