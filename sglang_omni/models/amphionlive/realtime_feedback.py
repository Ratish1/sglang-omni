# SPDX-License-Identifier: Apache-2.0
"""Relay the speech that comes after its input unit is done."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from pydantic import JsonValue

from sglang_omni.client.client import Client
from sglang_omni.models.amphionlive.frame_payloads import AMPHIONLIVE_OUTPUT_FORMAT
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)


class SpeechPublisher(Protocol):
    async def __call__(self, output: OutputChunk) -> None: ...


class AmphionLiveControlProxyClient:
    """Proxy Client for CoordinatorAdapter that hands it the speech of units already done."""

    def __init__(self, client: Client) -> None:
        self.client: Client = client
        self.publish: SpeechPublisher

    async def open_session(
        self,
        request: OmniRequest,
        *,
        limits: SessionLimits | None = None,
        session_id: str | None = None,
    ) -> SessionIdentity:
        return await self.client.open_session(
            request, limits=limits, session_id=session_id
        )

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        return await self.client.append_session(
            session_identity,
            chunk,
            ready_timestamp_ns=ready_timestamp_ns,
            ready_run_id=ready_run_id,
        )

    async def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        async for output_chunk in self.client.session_outputs(session_identity):
            if (
                output_chunk.kind == "data"
                and output_chunk.format == AMPHIONLIVE_OUTPUT_FORMAT
            ):
                # note (bianyutong): Speech arrives after its input unit is done, and the adapter drops outputs of finished units.
                await self.publish(output_chunk)
            else:
                yield output_chunk

    async def control_session(
        self,
        session_identity: SessionIdentity,
        event: TimedChunk,
        *,
        stages: list[str] | None = None,
        should_preempt: bool = False,
    ) -> None:
        await self.client.control_session(
            session_identity,
            event,
            stages=stages,
            should_preempt=should_preempt,
        )

    async def close_session(self, session_identity: SessionIdentity) -> None:
        await self.client.close_session(session_identity)

    def health(self) -> dict[str, JsonValue]:
        return self.client.health()


__all__ = ["AmphionLiveControlProxyClient"]
