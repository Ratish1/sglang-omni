# SPDX-License-Identifier: Apache-2.0
import asyncio
import base64
import io
import wave

import pytest

from sglang_omni.models.magenta_rt3.config import (
    INGEST_STAGE,
    MagentaRT3SessionPipelineConfig,
)
from sglang_omni.models.magenta_rt3.controls import StyleResolver
from sglang_omni.models.magenta_rt3.realtime import (
    MagentaRT3RealtimeAdapter,
    create_realtime_deployment,
)
from sglang_omni.models.magenta_rt3.session_hooks import IngestHooks, MagentaRT3Hooks
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import CONFIGURE
from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    ResponseFinished,
    ResponseStarted,
    UnitRead,
)
from sglang_omni.serve.realtime.schema import AudioReference
from sglang_omni.serve.realtime.types import ProtocolError, Unit
from tests.unit_test.fixtures.session_client import FakeSessionClient, start_sender
from tests.unit_test.magenta_rt3.conftest import FakeMusicCoCa, create_engine
from tests.unit_test.magenta_rt3.test_session_hooks import FRAME_SAMPLES, Session

MONO_AUDIO = {
    "input": {"format": {"type": "audio/pcm", "rate": 48_000}},
    "output": {"format": {"type": "audio/pcm", "rate": 48_000}},
}


class RecordingClient:
    def __init__(self) -> None:
        self.controls: list[tuple[TimedChunk, list[str] | None]] = []

    async def control_session(
        self, session_identity, event, *, stages=None, should_preempt=False
    ):
        self.controls.append((event, stages))


def test_capabilities_advertise_48_khz_mono_or_stereo_frames():
    deployment = create_realtime_deployment(
        RecordingClient(),
        MagentaRT3SessionPipelineConfig(model_path="model", max_sessions=2),
    )
    capabilities = deployment.capabilities
    assert (
        capabilities.input_sample_rate_hz
        == capabilities.output_sample_rate_hz
        == 48_000
    )
    assert capabilities.native_unit_ms == 40
    assert capabilities.output_modalities == ("audio",)
    assert capabilities.input_channels == capabilities.output_channels == (1, 2)
    assert capabilities.plugin_output_ports == ()
    assert capabilities.supports_sampling_updates
    assert capabilities.supports_instruction_updates
    assert capabilities.supports_reference_audio
    assert deployment.max_connections == 2


def test_negotiation_takes_model_controls_and_rejects_other_rates():
    deployment = create_realtime_deployment(
        RecordingClient(), MagentaRT3SessionPipelineConfig(model_path="model")
    )
    negotiation = SessionNegotiation(
        model="mrt3", capabilities=deployment.capabilities, limits=deployment.limits
    )
    config, _ = negotiation.negotiate(
        {},
        "CREATED",
        {"sglang": {"sampling": {"top_k": 40, "magenta_rt3": {"role": "bass"}}}},
    )
    opened, _ = negotiation.negotiate(
        config, "OPEN", {"sglang": {"sampling": {"magenta_rt3": {"role": "drums"}}}}
    )
    assert opened["sglang"]["sampling"] == {
        "top_k": 40,
        "magenta_rt3": {"role": "drums"},
    }
    with pytest.raises(ProtocolError):
        negotiation.negotiate(
            {},
            "CREATED",
            {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}},
        )
    with pytest.raises(ProtocolError):
        negotiation.negotiate(
            {}, "CREATED", {"sglang": {"sampling": {"magenta_rt3": {"role": "vocals"}}}}
        )


def test_update_sends_one_ordered_configure_to_ingest():
    client = RecordingClient()
    adapter = MagentaRT3RealtimeAdapter(client)
    adapter.session_identity = SessionIdentity("s")
    adapter.build_session_request(
        {"audio": MONO_AUDIO, "sglang": {"sampling": {"seed": 1}}}
    )
    asyncio.run(adapter.update_at_input({"sglang": {"sampling": {"seed": 1}}}, 0))
    assert client.controls == []
    asyncio.run(
        adapter.update_at_input({"sglang": {"sampling": {"seed": 2}}}, 100 * 1920 + 7)
    )
    ((event, stages),) = client.controls
    assert stages == [INGEST_STAGE]
    assert event.payload == {
        "type": CONFIGURE,
        "sampling": {"seed": 2},
        "instructions": None,
        "apply_from_sample": 100 * 1920,
    }


def test_invalid_updates_are_rejected_before_they_apply():
    client = RecordingClient()
    adapter = MagentaRT3RealtimeAdapter(client)
    adapter.session_identity = SessionIdentity("s")
    adapter.build_session_request(
        {"audio": MONO_AUDIO, "instructions": "warm jazz piano"}
    )
    with pytest.raises(ProtocolError) as rejected:
        asyncio.run(adapter.update_at_input({"sglang": {"sampling": {"top_k": 0}}}, 0))
    assert rejected.value.code == "invalid_request"
    with pytest.raises(ProtocolError):
        asyncio.run(
            adapter.update_at_input(
                {
                    "instructions": "techno",
                    "sglang": {"sampling": {"magenta_rt3": {"style_tokens": [1] * 12}}},
                },
                0,
            )
        )
    assert client.controls == []


def test_a_reference_recording_becomes_an_audio_style_prompt():
    adapter = MagentaRT3RealtimeAdapter(RecordingClient())
    reference = AudioReference(
        media_type="audio/wav", data=base64.b64encode(silent_wav()).decode()
    )
    request = adapter.build_session_request(
        {"audio": MONO_AUDIO, "sglang": {"reference_audio": reference}}
    )
    assert request.params["style_audio"] == reference.data
    with pytest.raises(ProtocolError):
        adapter.build_session_request(
            {
                "audio": MONO_AUDIO,
                "sglang": {
                    "reference_audio": reference,
                    "sampling": {"magenta_rt3": {"style_tokens": [1] * 12}},
                },
            }
        )


def silent_wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(48_000)
        writer.writeframes(bytes(48_000))
    return buffer.getvalue()


def test_the_output_channel_count_rides_on_the_open_request_only():
    client = RecordingClient()
    adapter = MagentaRT3RealtimeAdapter(client)
    adapter.session_identity = SessionIdentity("s")
    stereo_audio = {
        direction: {"format": {"type": "audio/pcm", "rate": 48_000, "channels": 2}}
        for direction in ("input", "output")
    }
    mono_request = adapter.build_session_request({"audio": MONO_AUDIO})
    stereo_session = {"audio": stereo_audio, "sglang": {"sampling": {"seed": 1}}}
    stereo_request = adapter.build_session_request(stereo_session)
    assert mono_request.params["output_channels"] == 1
    assert stereo_request.params["output_channels"] == 2
    asyncio.run(adapter.update(stereo_session))
    assert client.controls == []


def test_negotiation_grants_stereo_in_and_out():
    deployment = create_realtime_deployment(
        RecordingClient(), MagentaRT3SessionPipelineConfig(model_path="model")
    )
    negotiation = SessionNegotiation(
        model="mrt3", capabilities=deployment.capabilities, limits=deployment.limits
    )
    stereo_format = {"type": "audio/pcm", "rate": 48_000, "channels": 2}
    config, granted = negotiation.negotiate(
        {},
        "CREATED",
        {
            "audio": {
                "input": {"format": stereo_format},
                "output": {"format": stereo_format},
            }
        },
    )
    assert granted["input_audio_format"] == granted["output_audio_format"]
    assert granted["output_audio_format"] == stereo_format
    assert granted["input_audio_channels"] == granted["output_audio_channels"]
    assert granted["output_audio_channels"] == [1, 2]
    assert config["audio"]["output"]["format"] == stereo_format
    with pytest.raises(ProtocolError):
        negotiation.negotiate(
            {},
            "CREATED",
            {"audio": {"input": {"format": {**stereo_format, "channels": 3}}}},
        )


class StageClient(FakeSessionClient):
    """A session whose output is what the real stages emit for each input."""

    def __init__(self) -> None:
        super().__init__()
        self.generate = MagentaRT3Hooks(create_engine(max_rows=1))
        self.stage = Session(
            IngestHooks(StyleResolver(FakeMusicCoCa())), self.generate, "a", {}
        )

    def answer(self, chunk: TimedChunk) -> None:
        emitted_count = len(self.stage.emitted)
        self.generate.append_batch(
            [self.stage.ingest_unit(chunk.payload, eos=chunk.eos)]
        )
        for output in self.stage.emitted[emitted_count:]:
            self.outputs.put_nowait(
                OutputChunk(
                    self.identity,
                    0,
                    chunk.seq,
                    output.modality,
                    output.t_start_ms,
                    output.duration_ms,
                    output.payload,
                    output.format,
                    eos=output.eos,
                    turn=output.turn,
                )
            )


@pytest.mark.asyncio
async def test_the_accompaniment_is_one_response_that_ends_with_the_input():
    """The response opened on the first frame, which has no samples, and the stage's turn on the second, so the turn's end closed nothing and the client never got a response.done."""
    client = StageClient()
    adapter = MagentaRT3RealtimeAdapter(client)
    events = []

    async def sink(event, unit=None):
        events.append(event)

    wake = asyncio.Event()
    await adapter.open("rt", {"audio": MONO_AUDIO}, wake)
    sender = start_sender(adapter, sink, wake)
    await adapter.process(Unit(0, 0, bytes(FRAME_SAMPLES * 2), FRAME_SAMPLES))
    await adapter.process(Unit(1, FRAME_SAMPLES, b"", 0, eos=True))
    await asyncio.sleep(0.01)
    response, item = "session-o3", "session-o3-message"
    started, first_read, delta, audio_finished, finished, last_read = events
    assert started == ResponseStarted(response)
    assert isinstance(delta, AudioDelta) and len(delta.pcm) == FRAME_SAMPLES * 2
    assert audio_finished == AudioFinished(response, item)
    assert finished == ResponseFinished(
        response, item, "", True, "completed", "input_audio_ended"
    )
    assert first_read == last_read == UnitRead()
    await adapter.close()
    await sender
