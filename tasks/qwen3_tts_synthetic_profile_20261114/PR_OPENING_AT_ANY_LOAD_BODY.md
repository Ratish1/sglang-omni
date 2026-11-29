## Problem

Streamed CustomVoice requests for Ryan in English open with a silent codec frame. Since #1901 the vocoder withholds that frame's audio and decodes one more frame into the first chunk, so the client's first audio is speech and its playback lead stays the same. The first codec chunk carries the eligibility flag, and `latch_stream_contract` adds the extra frame to the stream's first-chunk width when that chunk arrives.

A request's result payload reaches the vocoder after its codec chunks, and stream done usually lands before it. The payload branch of `latch_stream_contract` then set the width again from the request parameters, which dropped the extra frame. When that happened before the stream's first decode ran, the first decode was planned on the reset width.

- At the default width the first chunk held only the silent frame. The trim cannot remove a whole chunk, so the client got the silent frame first.
- With a larger requested `initial_codec_chunk_frames`, the trim still ran and the first chunk came out one frame short.

Any request that finishes generating before its first decode starts is affected: short replies, and requests queued behind other first decodes. A two-frame reply sent alone opened with the silent frame every time.

## Change

- The payload no longer sets a stream's first-chunk width. The engine's stream adapter puts the request's `initial_codec_chunk_frames` on the stream's first codec chunk, beside the eligibility flag, from the same request parameters. That chunk's metadata is now the width's only source, so the payload changes nothing whether it lands before the first chunk or after it.
- The adapter is the only producer of Qwen3-TTS codec chunks, and every transport between the stages keeps the metadata except device events.
- A stream without a requested width now keeps the configured width in every message order. A payload landing first used to resolve it again and clamp a configured `initial_chunk_frames` above `stream_stride` to the stride. Every shipped width is at or below the stride, where that write changed nothing.
- The live-stream limit on the trim (`suppress_bootstrap_max_streams`, 24) is unchanged.

## Results

Eligible requests released together on one H200, 1.7B CustomVoice, Ryan, `language: "English"`, streamed. Request events show which requests the engine finished before their first decode was dispatched. Silent openings per round, main `dfb6b43b3` against this change:

| Requests | Main | This change |
|---|---|---|
| 1 | 1 / 1 / 1 / 1 | 0 / 0 / 0 / 0 |
| 16 | 3 / 2 / 3 / 2 | 0 / 0 / 0 / 0 |
| 24 | 3 / 3 / 2 / 2 | 0 / 0 / 0 / 0 |
| 48 | 30 / 48 / 48 / 48 | 24 / 24 / 24 / 24 |

- Each request generates two frames (`max_new_tokens: 2`). On main every silent opening is a request the engine finished before its first decode, whose first decode then took one frame. With this change every such request takes two frames and opens with speech.
- At 48 requests the 24 streams past the live-stream limit keep the silent frame on both, by design. On main the others lost the extra frame as well whenever their payload landed before their first decode.
- With `initial_codec_chunk_frames: 4` and five frames per request, every request the engine finished before its first decode took 4 frames first on main, at 1, 16, 24 and 48 requests. With this change every such request takes 5.
- Streams not eligible for the trim (`language: "auto"`) with no requested width, or with 0, 1, 4 and 8, take first chunks of 1, 16, 1, 4 and 8 frames on main and with this change alike, at every count. The requested width reaches the vocoder through the first chunk.
- Every run ended with no codec slot held, no arena exhaustion, no left-context fallback and no graph replay failure.

Longer requests finish well after their first decode, so this change does not move them. Ordinary sentences with `initial_codec_chunk_frames: 8` open with speech at 1, 16 and 24 requests, and at 48 the 24 streams past the limit open with the silent frame, on main and with this change alike.

SeedTTS EN sends no language and no requested width, so no request is eligible, and on main the removed write set the default width again. CustomVoice, all 1,088 prompts, main `dfb6b43b3` against this change on one H200, both orders, streaming at 16 and 64 concurrent requests:

| | 16 requests | 64 requests |
|---|---|---|
| First audio mean | 22.7 / 22.1 → 22.1 / 22.0 ms | 38.2 / 38.5 → 38.4 / 38.2 ms |
| RTF | 0.0951 / 0.0930 → 0.0936 / 0.0932 | 0.2225 / 0.2215 → 0.2237 / 0.2218 |
| Requests per second | 35.4 / 35.8 → 35.7 / 35.7 | 60.1 / 59.8 → 60.2 / 60.3 |

- WER 2.01 / 1.93 % → 1.88 / 2.44 %, below 50 % WER 1.49 / 1.35 % → 1.57 / 1.36 %. Main's own reads on this node over earlier pairs span 1.36 to 2.48 %.
- Every request's first chunk is the same 3,840 bytes on both.
- Seeded requests sent one at a time, with and without a language, streamed and whole, are byte-identical to main.

## Tests

- `test_qwen3_tts_bootstrap_suppression_keeps_the_extra_frame_when_the_payload_lands_before_the_first_decode` builds five codec frames of an eligible stream with `initial_codec_chunk_frames: 4` through the engine's stream adapter, delivers them, then stream done and the payload, and runs the first decode from the queue. The first message must hold the four frames after the silent one. On main it holds three.
- `test_qwen3_tts_configured_initial_chunk_is_message_order_independent` configures `initial_chunk_frames: 6` with `stream_stride: 4`. A stream whose payload lands first and one whose chunk lands first must both start at six frames. On main the payload-first stream starts at four.
- Four tests sent the requested width on the payload only, which the engine never does alone. They now send it on the first codec chunk as the adapter does, and keep their assertions: `test_qwen3_tts_initial_chunk_override_is_message_order_independent`, `test_qwen3_tts_streaming_vocoder_request_override_resizes_only_first_chunk`, `test_qwen3_tts_streaming_vocoder_zero_override_with_ramp` and `test_qwen3_tts_streaming_vocoder_zero_initial_chunk_uses_steady_stride`.
