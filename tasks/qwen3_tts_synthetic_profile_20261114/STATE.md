# Qwen3-TTS at c1, c16 and c64 (from 11-15)

Goal: faster first audio and decode at c1, c16 and c64, and ahead of Pipeshift's H100 bar at every load.

- The C++ persistent predictor is set aside. On its own branch it measured 15 % faster than CuTe DSL at 1 row and 2 % slower at 16, and it covers no 64-row decode. Numbers are in `BRANCH_RESULTS.md`.
- Upstream main `bac76771a` has no Qwen3-TTS commit after the profiled `13364eb45`.

## External bar: Pipeshift (read 10-27, restored here 11-15)

The 10-27 notes lived in `tasks/qwen3-tts-perf/STATE.md`, which is gone from the Mac. The text below is restored from the session record. The bar kit is on `feat/omni-step-profiler` under `tasks/qwen3-tts-perf/box/bar_20261027/`.

**Their setup** (`pipeshift.com/all-posts/qwen3-tts-benchmark-h100`):
- Qwen3-TTS 1.7B CustomVoice in one preset voice, over the 1,088 SeedTTS EN sentences.
- Nari Labs' open client, unmodified: full text over HTTP, audio streamed back.
- Poisson arrivals at 1, 4, 8, 12, 20, 30 and 40 req/s; 30 s warm-up and 120 s measured; three seeds; one H100 SXM per run.
- Time to first audio is measured to the first audible sound: from the request's send to the first point where DC-removed RMS over 20 ms windows (10 ms hop) reaches -45 dBFS for two windows in a row.
- A load where more than 5 % of requests fail gets no p95.

**Their p95 time to first audio**, ms, with the median in brackets:

| req/s | Pipeshift | Nari Labs | SGLang-Omni | vLLM-Omni tuned |
|---|---|---|---|---|
| 1 | 24.6 (12.7) | 28.4 (18.7) | 45.7 (32.9) | 154.1 (139.5) |
| 4 | 24.6 (13.6) | 32.0 (21.3) | 53.6 (36.8) | 167.3 (144.6) |
| 8 | 25.7 (14.2) | 34.5 (23.8) | 57.8 (40.5) | 183.2 (153.1) |
| 12 | 26.0 (14.6) | 38.6 (26.5) | 64.5 (43.3) | 203.3 (167.3) |
| 20 | 28.4 (15.8) | 54.3 (33.5) | 121.4 (54.4) | 282.8 (215.6) |
| 30 | 30.7 (18.1) | failed 45.6 % | 925.5 (142.2) | 4,394.0 (2,135.6) |
| 40 | 33.7 (20.2) | failed 87.6 % | failed 49.3 % | failed 14.1 % |

**Our last run of their bar**: main `e9c058462` (10-28), one H100, their client unmodified, three seeds. Audible p95 at 1 to 40 req/s:

| req/s | 1 | 4 | 8 | 12 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|---|
| Our p95 | 28.8 | 29.5 | 28.8 | 30.3 | 30.8 | 34.6 | 97.6 |
| Our p50 | 17.0 | 18.3 | 19.2 | 19.5 | 20.4 | 21.7 | 23.5 |

Every request succeeded. Up to 30 req/s we trailed their p95 by 2 to 5 ms, and their p50 by 4 to 5 ms. At 40 req/s, 80 ms of leading silence made the whole gap (first-byte p95 29.4 ms).

**What they name against us, and its status on main `bac76771a`:**

| Item | Where it lives | Status |
|---|---|---|
| Leading silence (80 ms at p95) once more than 24 requests stream | #1901's bootstrap-frame trim, gated by `suppress_bootstrap_max_streams` = 24 (`streaming_vocoder.py:1608`) | Open. Held `fix/qwen3-tts-load-independent-opening` (10-27, base `72b776c9c`) needs rebuilding from main |
| HTTP 503 at 40 req/s | Fixed 64 running and 64 queued (`config.py:37-38`). SGLang sizes the running bound from KV and leaves the queue unbounded | Open |
| Saturation from 20 to 30 req/s | Decode throughput at high batch (ranked below) | Open |
| p50 4 to 5 ms behind at low load | The first-audio path | Open. Held `perf/qwen3-tts-first-chunk-no-wait` measured 1 to 2 ms off first audio (10-27); it waits on its SeedTTS throughput pair |

Open differences from Nari's engine (read 10-27, `nari_reference_20261027.md`):
- The prompt mode. CustomVoice forces `non_streaming_mode = True` (`request_builders.py:489`), which is official's default; Nari honours the client's `false`.
- No host wait on the first two frames.
- One deadline order across talker, predictor and codec.
- FP8 talker gate and up projections.

## Ranked by measured size on main (synthetic profile, H100, `RESULTS_MAIN13.md`)

Decode step:

| ms per step | c1 | c16 | c64 |
|---|---|---|---|
| Step | 4.48 | 5.61 | 9.28 |
| Code predictor | 2.41 | 2.51 | 4.22 |
| Talker | 1.99 | 2.78 | 3.86 |
| Rest, mostly host | 0.08 | 0.32 | 1.20 |

- **Predictor:** CuTe DSL (opt-in) covers 32 rows at most, and nothing custom covers c64.
- **Talker at c1:** about 1.0 of 1.8 ms kernel time is eight small kernels a layer.
- **Host at c64:** `write_feedback_buffers` 1.3 ms mean, `get_next_batch_to_run` 1.2 ms, and 64 vocoder messages a step.
- **Vocoder:** beside vocoder follow-ups, the talker runs +99 % and the predictor +177 % at c64 (10-24 ledger).

**The GIL at c64** (`gil_owners.py` on `main13/attribution/decode_bs64`; main `13364eb45`, which is today's Qwen3-TTS code; under the profiler, 294 steps over 3,061 ms, about 10.4 ms a step):

| Pipeline process thread | Holds, ms a step | Waits, ms a step |
|---|---|---|
| Talker scheduler | 3.01 | 2.75 |
| Vocoder follow-up workers (2) | 1.37 | 3.98 |
| Unnamed threads | 0.78 | 1.31 |
| Vocoder message thread | 0.71 | 0.72 |

- The lock is held 56 % of the window. Other threads hold it 2.86 ms a step, and that is time the talker scheduler waits.
- **The scheduler's own hold**, 2.14 ms a step under `execute`:
  - `prepare_and_forward` 1.34, of which `write_feedback_buffers` 0.57 (a Python loop over rows);
  - `finalize` 0.45;
  - `post_process_outputs` 0.37;
  - `emit_stream_output` 0.33 (64 stream messages);
  - `get_next_batch_to_run` and `process_batch_result` 0.22 each.
- **The vocoder's hold:**
  - `handle_message` 64 times a step at 8.9 µs, 0.57 ms a step;
  - `vocoder.followup[streams=8]` about 0.95 ms a batch, about 0.48 ms of it in `launch_decode_plans`.

**Served SeedTTS on main `bac76771a`, Base streaming** (`served_profile.py --mode attribution`, `served_profile_main/attribution`, 3 s windows during steady load). The profiler inflates Python, so read shares, not absolute times.

| Per talker step | c1 | c16 | c64 |
|---|---|---|---|
| Step (window / steps) | 5.3 ms (580) | 7.3 ms (419) | 13.0 ms (112, of which 46 prefills) |
| Scheduler holds the GIL | 1.44 ms | 2.33 ms | 3.68 ms |
| Scheduler waits for it | 0.23 ms | 1.51 ms | 4.36 ms |
| Other pipeline threads hold it | 0.29 ms | 1.75 ms | 4.61 ms |

At c64 the other holders, per step:
- vocoder follow-up and initial workers 1.79 ms;
- preprocessing pool 1.24 ms, that is 1.6 to 1.9 ms per request in `preprocess_qwen3_tts_payload`, at 68 req/s;
- unnamed threads 1.05 ms;
- vocoder message thread 0.52 ms (4,186 messages at 11 µs).

Other readings:
- **Talker stream at c64:** its kernels total 826 ms over 112 steps, about 7.4 ms a step against a 13.0 ms step, so it waits on the host about 40 % of the time.
- **The fp32 reference encoder** adds 170 ms of kernels on its own stream in the c64 window.
- **At c1** the scheduler's own Python is the whole host cost. The first vocoder chunk holds the GIL 0.65 ms (`vocoder.initial[streams=1]`), and a one-stream follow-up 0.3 to 0.37 ms.

**GIL owners by function, served c64** (`served_profile.py --mode pyspy`, `py-spy --gil --threads --subprocesses`, a 30 s window inside a three-pass c64 load; `pyspy_digest.py`, `served_profile_main/pyspy/base_stream_c64.pyspy.txt`). py-spy samples about 46 Hz on the pipeline process's 251 threads, so read shares.

Pipeline process, 1,138 samples holding the lock:

| Holder | Share |
|---|---|
| Talker scheduler | 50 % |
| Vocoder follow-up and initial workers and the vocoder scheduler | 27 % |
| Preprocessing pool | 17 % |
| Main thread stream routing (`drain_outbox`, `route_stream_run`, ZMQ sends) | 5 % |

Within the scheduler (inclusive, of 564 samples):
- **`execute` 40 %:**
  - forward host side 16 %;
  - `before_decode` 12 %;
  - `sample_next_token_ids` 8 % (SGLang's `top_k_top_p_min_p_sampling_from_probs_torch`);
  - finalize 6 %.
- **`process_batch_result` 15 %:**
  - `emit_stream_output` 7 %, of which `stream_output_builder:2195`, a per-row `.to(long)`, is 3 %;
  - `result_adapter` 4 %.
- **`get_next_batch_to_run` 12 %**, mostly the coalesced prefill pick.
- **`process_input_requests` 3 %:** `build_sglang_qwen3_tts_request` and `adopt_prepared_tensors`.

The hottest innermost frames are per-row: the stream output builder, `decode_row`'s device and dtype check, `apply_sglang_qwen3_tts_result`, `prepare_decode_buffers:1354-1355`, `append_decode_input_history`, `reset_padding`.

The API process is separate (217 samples on its own GIL): HTTP streaming and PCM encoding.

**Unseeded repeat** (`served_profile_main/pyspy`, kit `6fe6d831b`; the seeded capture above moved to `pyspy_seeded`). The pipeline process holds the lock for 1,072 samples:

| Holder | Share |
|---|---|
| Scheduler | 50 % |
| Vocoder workers and scheduler | 23 % |
| Preprocessing pool | 21 % |
| Main-thread routing | 5 % |

Within the scheduler:

| Part | Share |
|---|---|
| `before_decode` | 16 % |
| Forward host side | 11 % |
| Sampling and logit shaping | 9 % |
| `emit_stream_output` | 7 % |
| Coalesced prefill pick | 7 % |
| `update_running_batch` | 3 % |

The innermost per-row frames are the same as seeded: `decode_row`, `stream_output_builder:2195`, `prepare_decode_buffers:1354`.

First audio (Base, 20 s references):

| | c1 | c64 |
|---|---|---|
| Total | 33 ms | about 390 ms |
| Preprocessing | 18.6 ms | 68.3 ms a request |
| Of it, speaker mel on the CPU | 12.0 ms | 18.1 ms |
| Reference encode | one clip at a time, fp32 | 64 clips in series, about 430 ms |

- The CPU mel is official's bits. A device mel is a numerics change, gated on SIM and WER.
- CustomVoice has no reference to preprocess. Its c1 first audio is host hops: on 10-27, 18.1 to 18.9 ms p50 from preprocessing inbox to the chunk, of which the first vocoder decode took 5.2 ms (a 2 ms batch window, then 3.2 ms of host work).

## Baseline of main `bac76771a`, one H100 (11-15, `served_baseline.py`, SeedTTS EN 1,088 prompts, seed 1234)

**These served cells, the first-chunk and opening served cells, and the first two py-spy captures ran seeded** (`--seed 1234`, carried over from the #3477 review driver). Our A/B protocol is unseeded.

- A seeded batch samples the talker's layer 0 through SGLang's torch `top_k_top_p_min_p_sampling_from_probs_torch`, which sorts the full vocab per row. Unseeded batches do not take it.
- Both arms of each served A/B were seeded, so the comparisons hold. The absolute numbers include that sampler.
- Pipeshift's bar (Nari's client) was unseeded throughout.
- The drivers are unseeded from kit `6fe6d831b`.

| Cell | First audio mean / median / p95, ms | RTF mean | Throughput, req/s | Max underrun p95 |
|---|---|---|---|---|
| Base stream c1 | 18.4 / 19.7 / 22.5 | 0.0656 | 3.70 | 0 |
| Base stream c16 | 30.6 / 27.7 / 43.8 | 0.1034 | 37.6 | 0 |
| Base stream c64 | 51.6 / 39.8 / 133.1 | 0.2255 | 68.0 | 0 |
| CustomVoice stream c1 | 12.0 / 11.8 / 13.2 | 0.0636 | 3.38 | 0 |
| CustomVoice stream c16 | 18.2 / 17.9 / 21.9 | 0.0927 | 36.5 | 0 |
| CustomVoice stream c64 | 28.4 / 21.8 / 121.2 | 0.1790 | 74.7 | 0 |

| Whole-request cell | Latency mean / median / p95, ms | RTF mean | Throughput, req/s |
|---|---|---|---|
| Base c1 | 265 / 259 / 382 | 0.0645 | 3.78 |
| Base c16 | 398 / 388 / 571 | 0.0970 | 40.0 |
| Base c64 | 773 / 762 / 1,139 | 0.1887 | 80.8 |

- SeedTTS references are a few seconds long, so Base's c1 first audio is about 18 ms. The 12 ms CPU speaker mel of the 20 s synthetic references does not appear at this length.

**Pipeshift's bar on main `bac76771a`**: seeds 0, 1 and 2 (`baseline_main/bar/main_s{0,1,2}`), median of seeds, ms. Every request succeeded, with no underrun. Seeds agree within 1 ms except the p95 at 1 req/s (21.9, 29.3, 24.7).

| req/s | 1 | 4 | 8 | 12 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|---|
| Audible p95 | 24.7 | 31.5 | 30.9 | 31.1 | 32.4 | 37.0 | 100.1 |
| Pipeshift p95 | 24.6 | 24.6 | 25.7 | 26.0 | 28.4 | 30.7 | 33.7 |
| Audible p50 | 19.5 | 19.5 | 20.5 | 20.4 | 21.3 | 22.6 | 25.4 |
| Pipeshift p50 | 12.7 | 13.6 | 14.2 | 14.6 | 15.8 | 18.1 | 20.2 |
| First byte p95 | 21.5 | 22.7 | 23.5 | 24.2 | 26.3 | 29.2 | 30.8 |
| Leading silence p95 | 0 | 10 | 10 | 10 | 10 | 10 | 80 |

- **At 40 req/s** the leading silence p95 is 80 ms and the first-byte p95 is 30.8 ms. The 24-stream gate is the whole gap.
- **Why Nari's client sees a later first byte than the SeedTTS client** (18.6 against 11.8 ms at c1): its request sends `language: "English"`, so the bootstrap trim applies to Ryan. That holds the first chunk for one more frame, one more talker and predictor step, about 4.5 ms at c1. The SeedTTS client sends no language, so the trim stays off.
- **The audible floor** is prefill, two decode steps and the first vocoder chunk. On top of it (10-27 split):
  - the 2 ms first-chunk wait;
  - 3.2 ms of host work in the first vocoder decode;
  - preprocessing and admission, about 3 ms.
- A faster c1 decode step counts twice in audible first audio.

## A/B on one H100 (11-15, after main's baseline, one run each)

`perf/qwen3-tts-first-chunk-from-queue` `5d18dc578`, served streaming cells (`ab_20261115/firstchunk/served`):

| Cell | First audio mean / median / p95, main → branch | RTF, main → branch |
|---|---|---|
| Base c1 | 18.4 / 19.7 / 22.5 → 17.0 / 18.8 / 20.5 | 0.0656 → 0.0652 |
| Base c16 | 30.6 / 27.7 / 43.8 → 27.4 / 26.6 / 39.9 | 0.1034 → 0.1014 |
| Base c64 | 51.6 / 39.8 / 133.1 → 49.3 / 38.4 / 128.7 | 0.2255 → 0.2190 |
| CustomVoice c1 | 12.0 / 11.8 / 13.2 → 11.0 / 10.9 / 11.5 | 0.0636 → 0.0636 |
| CustomVoice c16 | 18.2 / 17.9 / 21.9 → 17.4 / 17.4 / 20.3 | 0.0927 → 0.0926 |
| CustomVoice c64 | 28.4 / 21.8 / 121.2 → 27.5 / 21.5 / 110.2 | 0.1790 → 0.1818 |

- First audio is lower in every cell, on mean, median and p95. No cell had an underrun.
- The RTF changes are within ±3 % and go both ways. Main's repeat at the end of the queue gives the drift band.

The same branch on Pipeshift's bar, seeds 0 to 2, median of seeds, main → branch, ms. Every request succeeded, with no underrun.

| req/s | 1 | 4 | 8 | 12 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|---|
| Audible p50 | 19.5 → 17.1 | 19.5 → 18.9 | 20.5 → 19.7 | 20.4 → 20.1 | 21.3 → 20.7 | 22.6 → 22.0 | 25.4 → 25.0 |
| First byte p50 | 19.5 → 17.1 | 19.4 → 18.6 | 20.3 → 19.4 | 20.1 → 19.8 | 20.9 → 20.5 | 22.1 → 21.5 | 22.4 → 22.0 |
| First byte p95 | 21.5 → 21.2 | 22.7 → 21.8 | 23.5 → 22.8 | 24.2 → 24.3 | 26.3 → 25.7 | 29.2 → 28.7 | 30.8 → 30.7 |
| Audible p95 | 24.7 → 29.0 | 31.5 → 30.1 | 30.9 → 30.2 | 31.1 → 30.5 | 32.4 → 31.4 | 37.0 → 38.2 | 100.1 → 99.0 |

`fix/qwen3-tts-opening-at-any-load` `7bbc943b2` on Pipeshift's bar at the rates where more than 24 streams are live, seeds 0 to 2, median of seeds (all three seeds in brackets for the p95 at 40), main → branch, ms. Every request succeeded, with no underrun and no stall.

| req/s | 20 | 30 | 40 |
|---|---|---|---|
| Audible p95 | 32.4 → 31.9 | 37.0 → 34.1 | 100.1 → 37.2 (36.8 to 37.6) |
| Audible p50 | 21.3 → 21.2 | 22.6 → 22.6 | 25.4 → 24.1 |
| First byte p50 | 20.9 → 20.9 | 22.1 → 22.3 | 22.4 → 23.7 |
| First byte p95 | 26.3 → 26.5 | 29.2 → 29.1 | 30.8 → 32.1 |
| Leading silence p95 | 10 → 10 | 10 → 10 | 80 → 10 |

- **At 40 req/s** the gap to Pipeshift's p95 (33.7) goes from 66.4 to 3.5 ms.
- **The cost** is the extra first-chunk frame above 24 streams: about 1.3 ms of first byte at 40 req/s.
- **No continuity cost:** #1901 gated the trim on stream count for continuity, and at these loads the branch shows no underrun and no stall.

`fix/qwen3-tts-honor-prompt-mode` `e72d22744` on Pipeshift's bar (Nari's client sends `non_streaming_mode: false`), seeds 0 to 2, median of seeds, main → branch, ms. Every request succeeded, with no underrun.

| req/s | 1 | 4 | 8 | 12 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|---|
| Audible p50 | 19.5 → 16.8 | 19.5 → 19.1 | 20.5 → 19.9 | 20.4 → 20.4 | 21.3 → 21.3 | 22.6 → 22.5 | 25.4 → 25.3 |
| First byte p95 | 21.5 → 21.1 | 22.7 → 22.0 | 23.5 → 23.0 | 24.2 → 24.5 | 26.3 → 26.5 | 29.2 → 29.0 | 30.8 → 30.8 |

- The shorter prefill shows at 1 req/s (−2.7 ms, outside the 1.2 ms band at that rate) and fades by 12 req/s, where prefills share steps.
- **WER at 1 req/s, seed 0, Qwen3-ASR** (`bar_wer.py`): main 2.11 % (1.85 % without its one sample over 50 %), branch 1.43 % (none over 50 %), over 136 requests each.
- A full SeedTTS EN WER with `non_streaming_mode: false` is the gate before a PR.

**First-chunk branch, unseeded ABAB** (`ab_unseeded_20261115/{main_1,firstchunk_1,main_2,firstchunk_2}`, streaming SeedTTS EN, 1,088 prompts per cell, every request completed).

| Cell | First audio mean, main → branch (pair 1 / pair 2), ms | RTF, main_1 / branch_1 / main_2 / branch_2 |
|---|---|---|
| Base c1 | 17.5 → 17.2 / 17.4 → 17.0 | 0.0642 / 0.0642 / 0.0640 / 0.0641 |
| Base c16 | 27.5 → 27.0 / 27.8 → 26.7 | 0.0993 / 0.0998 / 0.0991 / 0.0996 |
| Base c64 | 52.5 → 50.6 / 52.1 → 49.4 | 0.2162 / 0.2186 / 0.2157 / 0.2164 |
| CustomVoice c1 | 11.6 → 10.8 / 11.5 → 10.9 | 0.0625 / 0.0625 / 0.0626 / 0.0626 |
| CustomVoice c16 | 17.8 → 17.2 / 17.7 → 17.1 | 0.0907 / 0.0910 / 0.0910 / 0.0911 |
| CustomVoice c64 | 28.3 → 26.9 / 27.7 → 26.6 | 0.1758 / 0.1770 / 0.1770 / 0.1770 |

- First audio mean and median are lower in every cell in both pairs. Main against main moves at most 0.6 ms.
- RTF stays within main's own repeat band (up to 0.7 %). It leans 0.3 to 1.1 % higher at c16 and c64, which this repeat does not resolve. The seeded −2.9 % at Base c64 was noise.

**Tracing the first-chunk branch's RTF lean** (py-spy `--gil`, `firstchunk_profile/{main,firstchunk}`, served unseeded c64 and c16):
- The first-chunk worker's lock samples rise 58 → 69 at c64 and 36 → 44 at c16. The follow-up workers are level (199 → 206, 124 → 113). Without the 2 ms wait, each first chunk is a batch of its own and pays the batch's fixed host cost alone.
- The largest single piece of that cost is not batching. `Qwen3TTSCodecStateArena.acquire` → `zero_slot` (`codec_state_arena.py:224-227`) takes 280 of the worker's 690 ms inclusive. Every acquire built, in Python, a new list of views of the slot's rows of every state buffer and K/V ring before its one `_foreach_zero_` launch.
- The storage tensors are created once in the constructor and only written in place; gather and eager states replace tensors in their own copies. So the views can be built once per slot.
- **Fix:** `perf/qwen3-tts-codec-slot-views` `45f189833` (tree `2b0274b2d`) keeps `slot_buffers`, built in the constructor; `zero_slot` launches over the slot's cached list. The existing tests `test_arena_slot_reuse_starts_from_a_cold_state` and `test_arena_acquire_zeroes_only_the_acquired_slot` hold the contract.
- **Measurement:** served unseeded streaming at c1, c16 and c64, run in alternating order, twice: main, slot views alone, and `test/qwen3-tts-first-chunk-slot-views` `3e360e05e` (tree `8fd9a022b`), the first-chunk branch with slot views (`ab_slotviews_20261115`).

  | Cell | Slot views vs main, round 1 / round 2 | First chunk plus slot views vs main, round 1 / round 2 |
  |---|---|---|
  | Base c64 first audio mean | −2.6 / −0.8 ms | −3.0 / −2.4 ms |
  | CustomVoice c64 first audio mean | −1.4 / −1.5 ms | −1.8 / −0.6 ms |
  | Base c64 RTF | −0.5 % / +5.0 % | +3.7 % / +2.4 % |
  | CustomVoice c64 RTF | −2.6 % / −1.7 % | −0.3 % / +5.1 % |
  | c1 first audio mean | within ±0.4 ms (CustomVoice round 2: +1.5) | within ±1 ms |

  - **Main against main** in this run: RTF within 0.3 %; CustomVoice c64 throughput 73.97 against 69.03 req/s, so c64 throughput is too noisy to read.
  - Round 2 of both branch arms is noisier (CustomVoice c1 13.2 ms, Base c64 RTF +5 %) while main's second run stayed level.
  - **Reading:** slot views lowers c64 first audio in both rounds, and its RTF is inside the noise. It does not remove the first-chunk branch's Base c64 RTF lean, which reads +2.4 to +3.7 % here (+0.3 to +1.1 % in the earlier ABAB).
  - **Next step for that lean:** a lean under 3 % gets a kernel census and loop ledger at c64, main against the branch: vocoder initial batch counts, graph replays and talker idle per step. Not more pairs.

**Census at served c64, unseeded** (`firstchunk_census/{main,firstchunk}`, nsys timing mode, probe labels, `census_digest.py`):

| | Main | First-chunk branch |
|---|---|---|
| Window | 1,846 ms, 134 talker steps, 13.8 ms a step | 1,278 ms, 90 steps, 14.2 ms a step |
| Decode step | 101 at 7.96 ms | 75 at 7.75 ms |
| Prefill step | 33 at 13.27 ms | 15 at 19.03 ms |
| Initial vocoder batches | 33 batches, 175 streams | 16 batches, 132 streams |
| Initial worker's share of the window (in batches) | 527 ms, 28 % | 441 ms, 35 % |
| One-stream initial batch | 7.3 ms | 14.3 ms |
| Initial batches of 9 to 16 streams | 43 to 65 ms | 22 to 57 ms |
| Follow-up batches of 8 streams | 4.8 ms | 5.0 ms |

- A Base first chunk decodes the reference's codes as left context, so it is a wide decode.
- **Main's initial worker** (CUDA runtime table): 43 graph launches for 33 batches, 1,027 eager launches for staging, and 123 `cudaEventSynchronize` calls totalling 96.7 ms. The follow-up workers spent 2.4 and 5.6 ms in syncs.
**Graph overlap at served c64** (`CUPTI_ACTIVITY_KIND_GRAPH_TRACE` joined to the launching thread):

| Talker graph | Arm | Graphs | Mean span | Overlapped by first-chunk graphs | Overlapped by any vocoder graph | Mean when first-chunk overlap > 20 % | Otherwise |
|---|---|---|---|---|---|---|---|
| Decode (graph 685) | Main | 81 | 3,281 µs | 12.1 % | 37.8 % | 3,664 µs (n=14) | 3,201 µs |
| Decode (graph 685) | Branch | 48 | 3,046 µs | 7.0 % | 28.7 % | 3,458 µs (n=4) | 3,009 µs |
| Predictor (graph 439) | Main | 81 | 4,643 µs | 4.2 % | 27.4 % | 4,604 µs (n=10) | 4,649 µs |
| Predictor (graph 439) | Branch | 48 | 4,770 µs | 4.7 % | 31.6 % | 6,896 µs (n=3) | 4,629 µs |

- Vocoder graphs (first chunks and follow-ups) run beside the talker's critical-path graphs on the same SMs for 27 to 38 % of their time.
- A talker graph that a first-chunk graph overlaps runs 14 % (talker decode, main) to 49 % (predictor, branch) longer.
- **The defect the first-chunk branch exposes:** nothing orders vocoder work against the talker's critical path. The 2 ms wait only moved some of it aside. It is the same mechanism as the 10-24 ledger's "+99 % talker, +177 % predictor beside follow-ups at c64", and as Nari's one deadline order (10-27 notes).
- **The fix belongs there:** vocoder decodes scheduled around the talker's step, not concurrently with its graphs. The first-chunk branch then goes on top.
- **Next target, c64 first audio:** the initial worker's wide reference-context replays sharing the card with the talker, and its event waits. Which event each sync waits on is next. The timing mode's kernel-per-stream figures are near zero because graph trace mode records graphs whole, so read graph spans for device time.

**Same-card drift band.** The opening branch runs CustomVoice SeedTTS cells where its mechanism cannot act: the SeedTTS client sends no language, so the Ryan and English trim never engages. These cells are therefore an A/A of main's behaviour about 2.5 h apart.

| CustomVoice cell | First audio mean / median / p95, main → same behaviour | RTF | Throughput |
|---|---|---|---|
| c1 | 12.0 / 11.8 / 13.2 → 11.6 / 11.5 / 12.2 | 0.0636 → 0.0635 | 3.383 → 3.388 |
| c16 | 18.2 / 17.9 / 21.9 → 17.8 / 17.7 / 21.3 | 0.0927 → 0.0923 | 36.55 → 36.72 |
| c64 | 28.4 / 21.8 / 121.2 → 28.7 / 22.3 / 119.8 | 0.1790 → 0.1800 | 74.72 → 74.27 |

- **The band:** first audio within 0.5 ms on median, RTF and throughput within 0.6 %.
- **Against it, the first-chunk branch:** its first-audio drops of 0.9 to 3.2 ms on mean clear the band. Its c64 RTF changes (Base −2.9 %, CustomVoice +1.6 %) go both ways and need a repeat before either is read.

**Bar drift band.** Main's repeat, seed 0, run 3.5 h after the first (`ab_20261115/bar/main_aa_s0`):
- From 4 to 40 req/s, p50 moved within ±0.4 ms and first byte p95 within ±0.8 ms.
- At 1 req/s, the p50 moved −1.2 ms and the audible p95 swung from 21.9 to 29.8 ms, on 136 requests.

Against it:
- The first-chunk branch's bar p50 gains (0.3 to 0.8 ms from 4 to 40 req/s) sit at the band's edge, all in one direction.
- The opening branch's 40 req/s gain (63 ms) is far outside it.

- The audible p95 at 1 req/s comes from 136 requests. Main's own seeds gave 21.9, 29.3 and 24.7.
- Its tail there is the model's 10 ms opening quiet (leading silence p95 0 → 10 ms), which unseeded sampling varies. The first-byte p95 at that rate fell.

## Order of work

1. Baseline of upstream main `bac76771a` on one H100:
   - `served_baseline.py`: SeedTTS EN, full set, Base streaming and whole requests at c1, c16 and c64, CustomVoice streaming at c1, c16 and c64.
   - Pipeshift's bar with `bar_20261027/queue_baseline.sh`, three seeds.
2. Then the items by measured size in each regime. Each item gets its own branch from main, a design with file:line flow and its SGLang counterpart, a component bench, and the served A/B at c1, c16 and c64, plus the bar when it moves CustomVoice streaming.
3. Bar items first where they are fixes of a named defect: the load-independent opening, admission sized as SGLang sizes it, and the first-chunk wait.
   - Built 11-15 from main, in the A/B queue: `fix/qwen3-tts-opening-at-any-load` `7bbc943b2` (tree `cda960bb0`) and `perf/qwen3-tts-first-chunk-from-queue` `5d18dc578` (tree `16cc6d127`).
   - **Prompt mode:** `fix/qwen3-tts-honor-prompt-mode` `e72d22744` (tree `0fa6e1c70`), queued after the served profile, with Pipeshift's benchmark over three seeds and WER at 1 req/s against main.
     - Official `generate_custom_voice` and `generate_voice_design` default `non_streaming_mode=True` and accept `False`. `generate_voice_clone` defaults to `False`.
     - On main, `CreateSpeechRequest` drops the field, and the builder forces `True` for both named-voice tasks (since #527, kept by #1852).
     - The branch declares the field on the four request types, forwards it, and drops the forcing. The default is unchanged.
     - Drama3 still refuses the field through its `supported_speech_fields`.
   - **Admission: the user chose SGLang's unbounded queue (11-15).** #1449 had set a fast reject past 64 running plus 64 queued.
     - `fix/qwen3-tts-unbounded-waiting-queue` `bf88f7d8c` (tree `f51eb68ba`) drops `max_queued_requests` from both Qwen3-TTS defaults (`config.py` `generation_admission_defaults` and `engine_builder.py` `generation_defaults`). The coordinator then sets no in-flight cap (`mp_runner.py:79-82`), and the scheduler treats `None` as unbounded (`omni_scheduler.py:1557`, `:444`).
     - An operator's `max_queued_requests` still bounds both. The NPU example configs keep theirs.
     - Tests cover both bounds. The tuning doc is updated.
     - On the bar our peak in flight is 47, so no rate up to 40 req/s can change. The served check is Nari's client at 80 req/s, main against the branch.
     - **Measured at 80 req/s, seed 0** (`overload_20261115`):

       | Arm | Succeeded | Failures |
       |---|---|---|
       | Main | 5.4 % (515), all with underruns | 7,014 HTTP 503 |
       | Branch | 0 % | 1,971 timeouts at 120 s |

       - The branch's first byte reached p50 19.5 s and p95 49.3 s, and its largest playback stall was 29.3 s.
       - With no bound, every arrival is preprocessed in the pipeline process, under the same lock as the scheduler and vocoder, so the backlog starves the running streams.
       - SGLang's queue holds tokens only. Ours holds preprocessed requests, and the backlog keeps preprocessing more.
       - Both arms collapse at 80 while 40 is clean. A knee search at 50, 60 and 70 req/s for both arms runs next.
     - Held, not for a PR, until the queue stops preprocessing ahead of engine capacity.
     - **Knee, seed 0** (`overload_20261115/knee`):

       | Arm | 50 req/s | 60 req/s | 70 req/s |
       |---|---|---|---|
       | Main | 100 % succeed, first byte p95 29 ms | 4.5 % succeed (325), 4,678 HTTP 503, every success underruns | 90.9 % succeed, first byte about 1 s, 1 underrun |
       | Unbounded | 100 % | 0 %; the client dispatched only 33.8 of 60 req/s with thousands open, so this arm is partly client-bound | — |

     - **Root cause of the collapse** (main's `serve.log`): `Qwen3-TTS incremental Codec state arena is full (64 slots); this request uses the left-context decoder`.
       - Counts per minute of the log: 4 in the 50 req/s run, then 2,078, 3,020 and 1,745 per minute during the 60 req/s run, and 300 to 600 per minute at 70 req/s.
       - The arena holds `DEFAULT_QWEN3_TTS_CODEC_STATE_SLOTS = 64` stream slots (`streaming_vocoder.py:86`, from #1997), the same as the engine's running bound.
       - A slot is taken at a stream's first decode (`streaming_vocoder.py:1884`) and released at its final decode (`release_stream_resources`, `:1996`). A stream whose generation ended keeps its slot while the vocoder decodes its tail.
       - Once the vocoder falls behind, more than 64 streams are live. Each one over the limit takes the left-context decoder (`:1886-1893`), which costs more per chunk. That slows the vocoder, so more streams stay live: a feedback loop.
       - In-flight then sits at the 128 cap, the excess gets 503, and the admitted streams underrun.
       - The served cells at c1, c16 and c64 and the bar up to 40 req/s logged 0 arena-full fallbacks. The loop only starts past about 50 req/s open-loop.
     - **Fix at the root:** a stream that finds the arena full waits for a slot, keeping the incremental path, instead of taking the costlier decoder. A full vocoder then holds new streams' first audio back (backpressure) rather than slowing every stream. The unbounded queue is reassessed on top of that fix.
     - **Proof of the mechanism:** py-spy `--gil` on main at 60 req/s (`overload_20261115/pyspy/main_rps60.pyspy.txt`). The two follow-up workers hold the lock for 312 and 306 samples, against 85 and 72 in the served c64 cell. Nearly all of it is in `decode_group` (`streaming_vocoder.py:3348`), the left-context path only fallback streams take.
     - **Branch** `fix/qwen3-tts-wait-for-codec-slot` `73b3e655c` (tree `424e1fec5`), from main:
       - **Waiting instead of fallback:** with async decode, a full arena sets `awaiting_codec_slot` and returns no plan, not the fallback.
       - **The waiter list:** `plan_stream_decode` records the stream in `codec_slot_waiters` (oldest first, under `state_lock`).
       - **Wake-up:** every slot that returns to the arena (`release_codec_slot`, `finish_codec_slots`) schedules the oldest live waiter's first decode.
       - **End of generation:** `handle_stream_done` keeps a waiting stream on the async path, so it is not decoded whole on the message thread.
       - **Synchronous decoder:** keeps the fallback.
       - **Stats:** `slot_waits` is added.
       - **Tests:** a full arena holds the stream and a release reschedules it; a waiting stream whose generation ends stays on the async path.
       - **Normal load:** the served cells never fill the arena (0 fallbacks), so normal load takes main's path.
     - **Measured on Pipeshift's bar, seed 0, main → branch** (`overload_20261115/knee/slotwait_s0`; main at 80 from `overload_20261115/main_s0`):

       | req/s | Succeeded | First byte p50 / p95, ms | Underrun requests | Largest stall, ms | HTTP 503 (measured) |
       |---|---|---|---|---|---|
       | 60 | 4.5 % → 100 % | 47.0 / 95.3 → 19.1 / 26.5 | 2,529 → 0 | 548 → 0 | 4,678 → 0 |
       | 70 | 90.9 % → 100 % | 908 / 1,034 → 22.8 / 185 | 1 → 3 | 0.3 → 4.8 | 765 → 0 |
       | 80 | 5.4 % → 93.8 % (9,010) | 47.6 / 94.1 → 768 / 867 | 2,587 → 0 | 521 → 0 | 7,014 → 591 |

       - Past capacity (about 75 req/s on this load) the branch serves at capacity with clean audio and turns away only the excess.
       - The arena-full fallback no longer fires: 0 warnings, since the warning only remains on the synchronous path.
     - `test/qwen3-tts-slot-wait-unbounded` `1e0d175e2` (tree `06d1c6f24`) puts the unbounded-queue commit on top, for measurement only.

       | Arm | 70 req/s | 80 req/s |
       |---|---|---|
       | Slot fix alone | 100 %, first byte p50 / p95 22.8 / 185 ms | 93.8 % (591 HTTP 503), first byte 768 / 867 ms, 0 underrun |
       | Slot fix plus unbounded queue | 100 %, first byte 22.6 / 170 ms, 1 underrun | **100 % (9,601)**, first byte 7.8 / 13.1 s, 11 underruns, largest stall 51 ms |

       - With the slot fix, the unbounded queue behaves as SGLang's does: every request is served, and under sustained overload the wait grows by the excess, about 5 req/s here.
       - Without the slot fix the same queue served 0 %.
     - **PR order:** two mechanisms, two PRs. The slot wait goes first; the unbounded queue is stacked on it and depends on it.
     - **Opened as #4077, ready for review (11-16).** Head `f9bc7891b` (sglang_omni tree `4bc1fa14d`) is main `ea8216220` plus the PR's four files. Body: `PR_CODEC_SLOT_WAIT_BODY.md`. Results: `artifacts/qwen3-tts-synthetic-20261114/codec_slot_20261116/` (host-221, two H100s on NUMA node 1, servers pinned to half a socket each, clients on node 0).
       - **Design at the head:** `build_incremental_plan` owns the waiting queue (enter where the flag is set, leave where the slot is acquired). The planning-failure handler and `release_stream_resources` are the only other exits. Waiting streams are counted against `Qwen3TTSCodecStateArena.free_slots()` (the free list), not `num_slots - active_slots()`, which counts retired slots as free. With an empty queue nothing takes a lock.
       - **Overload, three seeds, same-time pair** (`bar_overload`): 60 req/s 1.1-1.7 % → 97.3-100 %; 70 req/s 84-87 % → 98-100 %; 80 req/s 23-79 % → 83-93 %. Fewer underruns at every rate. The branch's failures are HTTP 503 at the 128 in-flight cap. Main's own 80 req/s swung from 70 % to 23 % between two runs, so readings near the knee vary by run.
       - **Normal load:** every cell inside the same-node A/A band, first audio equal or better everywhere (`pair_final`, `c16_rounds_*`, `whole16_rounds_fix`, `c64_rounds_*`). WER 1.06 % → 1.06 %, SIM 71.47 → 71.54. `slot_waits` 0 and `exhausted` 0 in every normal-load server.
       - **A lean that did not repeat:** the first full pair read streaming c16 RTF +1.6 % in both orders (A/A in the next block: +0.5 %). The ABAB timing census (`c16_census`) put the fix arm's extra talker EXTEND time in `cudaMalloc` stalls of 26 to 47 ms (allocator growth on the talker and a preprocessing pool thread), with equal GPU time and less GIL wait. Four warm c16 rounds in both orders then read RTF -0.4 % against the same-block A/A's -0.1 %.
       - **Lesson for the pair protocol:** the first cell after a boot carries allocator growth and lazy loads, so a lean only in the first cell is read again on warm servers (`seedtts_pair.py --rounds N --rounds-cell CELL`) next to a same-block A/A before it is called a cost.
       - **The c64 RTF lean, profiled (11-17, new lease host-221 GPUs [4 5], `artifacts/qwen3-tts-synthetic-20261114/codec_slot_c64_20261117/`).** Warm rounds read c64 RTF +0.64 % on the fix (7 of 8 readings worse) against the A/A's +0.26 % (5 of 8), and c16 -0.41 % (7 of 8 better). `loop_pair.py` ran the loop probe and `ar_loop_ledger.py` on both arms at once, four blocks:
         - Own device time per step equal in every block (6.70 to 6.78 ms at c64).
         - Block 1 (main `/workspace`, fix `/data`): fix period +0.07 / +0.50 ms, extra in `loop.result`. Block 3 (both on `/data`): +0.40 / +0.17 ms, extra in `mr.forward` host time. Lock-traced block 2: fix -0.29 / -0.24 ms. The extra time moves between ranges from block to block, and the fix's median step is up in two orders and down in two.
         - A/A ledger (main against main, both on `/data`): period -0.31 / -0.08 ms, client RTF +3.1 / +0.5 %, as large as any fix reading.
         - Lock trace (`gil_owners.py`): the engine holds the lock 557 us per `process_batch_result` call on both arms; no thread group holds it longer on the fix in both orders.
         - The fix's added normal-path work measures 24 to 34 ns per call, about 6 calls per stream: about 0.16 us per 11 ms engine step at c64, 2,000 times below the step differences read.
         - Read: run-to-run variance of the c64 step tail, not a cost of the fix. No code path in the change can produce it.
       - **Review `tasks/pr4077_f9bc7891/REVIEW.md` (11-17): three P0 liveness stalls, all reproduced with the reviewer's probe on `f9bc7891b` (main completes each through its fallback).** F1: a slot returned between the failed acquire and the park was never handed out (the stream's own in-progress attempt counted as a pending wake). F2: a waiter cancelled after it was picked swallowed the turn, the next waiter parked beside a free slot. F3: with CUDA decode disabled, waiters never got a terminal error. Missed because picking (releasing thread) and claiming (initial worker) were split, tests asserted flags not output, and overload runs re-woke stranded waiters with steady releases.
         - **Fix `038a071bd` (now the PR head):** the initial worker alone admits (`admit_waiting_streams` at the start and end of every initial batch, claim and pick in one step under `state_lock`); a release only wakes it (`wake_codec_slot_admission`); a disabled decoder fails waiters and new streams take the fallback; `acquire()` retires a slot whose zeroing faults; F4 texts. Tests drain to exact audio, one result and row reuse; four fail on `f9bc7891b`. CPU suites 451 passed, accelerator 66 passed. Reviewer probe: all four scenarios complete.
         - **Serving, one slot (`slot_wait_serving.py`):** 1.7B Base and CustomVoice, six rounds each of 16 streams, 2 whole, 6 clients that give up before first audio (read deadlines 0.05 to 0.55 s) and 3 that drop after the first chunk, then an idle follow-up: every round complete, 114 and 112 waits, no fallback, no active slot after.
         - **Overload (host-221 GPUs [4 5], seeds 0 and 1):** 60 req/s 1.8 / 98.0 % → 100 %, 0 underruns; 70 req/s 90.3 / 89.7 % → 100 %, first byte p50 24 ms; 80 req/s 79.3 / 78.9 % → 92.8 / 92.6 %. Normal load, six warm passes against main on `/data`: c16 RTF +0.1 %, c64 +0.3 %, first audio mean and median equal or better.
     - **Coordinator waiting, branch `fix/qwen3-tts-admission-waits` `42c1bd93b` (not opened).** The engine-unbounded design was dropped after 100 req/s for 300 s read 59 s first byte and 1,382 underrun requests: SGLang's `_get_num_pending_tokens` sums `seqlen` over the whole waiting queue for every prefill batch (1.17 s of 20 s engine lock), every arrival is preprocessed at once, and built requests hold GPU embeddings. Instead requests past `running + queued` wait in the coordinator before preprocessing (deque of futures, oldest first; `forget_request` is the one release point; `--admission.max_waiting_requests`, `none` default for Qwen3-TTS, 0 restores main's 503), and the engine queue has no bound of its own by default (it refused bursts inside the coordinator's cap).
       - Verified: unit suites 796 passed; 200 CustomVoice streams at once on an idle server, 0 refused against 72 on the slot-fix head (65 coordinator, 7 engine per round); coordinator waiting with deadline cancels, every round complete.
       - **Open, so not regression-free:** under sustained overload the waiting requests still cost the running streams: 100 req/s, 180 s, 100 % complete but 556 underrun requests against 3 on the bounded arm (80 req/s: 110 against 0).
       - **Profile (11-18, host-221 GPUs [4 5], `artifacts/.../admission_20261118/profile100`, slot fix `038a071bd` against `42c1bd93b`, 100 req/s seed 0, py-spy on the API process 120 s in, per-thread CPU and a /health round trip every 2 s):** the waiting arm's API main thread runs 0.99 to 1.00 core (slot fix 0.25), /health p50 / p90 59.5 / 493 ms (1.1 / 1.5). The client runs 0.2 core on both. Of 1,782 lock samples on the API main thread, 1,178 (66 %) are the disconnect poll and most of the rest its asyncio overhead (slot fix: 30 of 266).
         - Why one poll is heavy: starlette's `is_disconnected()` opens an anyio cancel scope and cancels it; anyio 4's `CancelScope.cancel` builds its reason with `f" by {task}"`, which formats the task's repr (coroutine and callbacks through `inspect`), and filelock 4.2.4's process-wide Python audit hook (`_audit_fork_safety`) runs on each audited access in that repr. Then a `_deliver_cancellation` handle, a cancelled receive and a 50 ms timer.
       - **Fix `636861be0` (on the branch):** `wait_for_request_disconnect` awaits `request.receive()` until `http.disconnect`, one definition in `speech_to_text.py` that `openai_api.py` imports. Read on the box: uvicorn 0.54 h11 and httptools, starlette TestClient and httpx ASGITransport all block in receive after the body and return http.disconnect on close (uvicorn `connection_lost` sets the cycle's event). Every call site reads its body first (FastAPI body and form params, or `request.json()`). An abort for a never admitted request returns without a broadcast. Fakes now implement receive; a live uvicorn socket test aborts a stream whose client closes before first audio. CPU suites (serve, pipeline, Qwen3-TTS) 2,742 passed. `dev/qwen3-tts-disconnect-watch-alone` `690753df7` is the watch alone on the slot fix.
       - **With the watch, 100 / 80 req/s seed 0 (`overload_fix`):** API main thread 0.19 core (below the slot fix's 0.25), underrun requests 557 → 128 at 100 (slot fix 7), 110 → 40 at 80 (slot fix 1). Residual, so still not regression-free.
         - The residual underruns cluster in time (11, 9, 12, 17 streams in one second) and all sit 80 or 240 ms after a stream's first playable audio, its thinnest buffer (the slot fix's 7 have the same shape). /health caught 287, 213 and 113 ms stalls of the API loop at client seconds 97, 156 and 194; the last two hold clusters of 10 and 17.
         - **Bisect (`bisect_wait0`):** the branch with `--admission.max_waiting_requests 0` matches the slot fix (2 against 4 underrun requests, same completion and first byte), so the residual is the waiting itself; the watch alone takes the API loop from 0.26 to 0.20 core.
         - **Garbage collection (`gcprobe100*`, kit `gc_probe/sitecustomize.py`, `gc.callbacks` as SGLang's `configure_gc_logger`):** the waiting arm's API process runs a full collection every about 8 s whose pause grows with the queue, 66 ms at 27 s to about 460 ms once the client's 4,096 in-flight cap is reached; the slot fix's are 8 to 16 ms. The Nari client's own full collections reach 160 to 390 ms on the waiting arm (65 to 175 ms on the slot fix): it keeps every request's record, so part of what it counts as underruns is its own stall. The probe itself perturbs underrun counts (the slot fix read 288 and 446 with it), so its runs give pause lengths, not underrun baselines; within a probed run the waiting arm's excess (about 90 events) is what falls in its API pauses (82) and client pauses (46).
         - **Census (`census_burst.py`, 2,000 streams at once, 1,934 waiting):** a waiting request holds about 213 tracked objects in the API process, mostly framework: 41 closure cells, 30 coroutines (uvicorn, starlette, FastAPI and our await chain), 14 tuples, 13 lists, 12 bound methods, 10 deques, 3 tasks and futures, 2 async generators. Our own `RequestInfo` and `SpeechStreamOutcome` are about 1 %. So the per-waiter footprint cannot be cut enough, and CPython 3.12's full collection walks every unfrozen tracked object: an unbounded in-process queue means an unbounded pause for every running stream.
         - **Bound, measured against the slot fix (seed 0):** 512 waiting: underrun requests 3 / 4 at 100 req/s and 4 / 12 at 80, largest stall 81 against 41 ms at 100; 256 waiting: 7 / 4 and 2 / 5, largest stall 49 / 81 and 21 / 56 ms. Completion is the slot fix's at both rates (70 %, 88 %): waiting adds no throughput, so under sustained overload a served request waits for the queue ahead of it (first byte p50 4.5 s at 256, 8.1 s at 512, against 0.9 s). A burst up to 128 + N is absorbed with no refusal.
         - **Default 256 (`fc363edbc`):** 0.12 ms per waiter on this host's CPU keeps the added pause under half of a stream's 80 ms first chunk. `QWEN3_TTS_MAX_WAITING_REQUESTS` carries the provenance; the tuning doc states the trade and that `none` stalls running streams under sustained overload.
         - **Final head `ddd52d694` (default 256, merged with #4077's `dade67035`; `d77c2162d` adds a test only, same tree `f6d2c8198`) against `dade67035`:** overload seeds 0 / 1 at 100 req/s 70.3 / 69.8 → 69.7 / 69.8 %, underrun requests 2 / 7 → 4 / 3, largest stall 72 / 54 → 4.5 / 120 ms; at 80 req/s 86.6 / 87.9 → 85.8 / 87.3 %, underruns 4 / 6 → 3 / 7, largest stall 30 / 31 → 26 / 79 ms; first byte p50 0.9 → 4.6 s. Normal load (SeedTTS Base, both orders): every cell inside the A/A band (c16 first audio mean +0.4 ms, RTF +0.6 %; c64 median +0.6 ms, p95 -22 ms, RTF 0.0 %), WER 1.06 / 1.10 → 1.03 / 1.07 %, SIM 71.32 / 71.44 → 71.39 / 71.36; whole c64 three rounds both orders RTF -0.4 %, req/s +0.9 %. 384 streams at once (cap plus bound) all complete, none refused; the mixed round times 8 all complete. CPU suites 2,742 passed, accelerator 288 passed. `test_waiting_submit_cancelled_after_its_grant_passes_the_slot_on` (granted then cancelled) fails with the release removed. Draft body `PR_ADMISSION_WAIT_BODY.md`; not opened.
         - **Serving with the watch:** 200 streams at once, 0 refused in 3 rounds; the mixed round times 8 (216 requests, cancels while waiting and after the first chunk, default settings) every round complete with 0 refused (the slot fix refuses 10 to 38 per round). With `--engine-caps 8 8` the engine refuses bursts inside the coordinator cap, as SGLang's `_abort_on_queued_limit` counts every not-yet-running request against `max_queued_requests`; the tuning doc already says an explicit engine bound refuses bursts.
       - **Second review of #4077 (`tasks/pr4077_038a071b/REVIEW.md`, 11-18), both reproduced with the reviewer's `failure_probe.py` on `038a071bd`:**
         - F1: after a reset fault retires the only stream row, the stream behind the faulted one and every new stream park forever with the decoder enabled (`acquire()` returns None for good, nothing will release a row).
         - F2: the fatal drain clears the waiting flags under `state_lock`, then fails each stream after releasing it; a later waiter's `stream_done` in that gap takes the base class's synchronous finish (`decode_delta`), decoding after decode was disabled, and its error is then suppressed.
         - Fix `dade67035` (`dev/qwen3-tts-slot-retire-and-fatal`): `Qwen3TTSCodecStateArena.usable_slots()` (not retired, held or free; it only shrinks) under the arena lock; `can_wait_for_codec_slot()` = async, decode enabled, usable > 0, consulted only when the queue is non-empty or acquire failed (the normal path takes no extra lock); admission sends each waiter to the left-context decoder once usable is 0, and commits each failed waiter's error and `abort_state` under the lock that drains it (only the external abort callback runs after); one `leave_incremental_path` helper for the three fallback sites. Tests: the reset-fault case now has a stream behind and a later stream, all three stream every sample; the fatal case has two waiters with the second's done delivered as soon as the lock is released, one error each and no `decode_delta`; the arena case covers temporary against permanent exhaustion and no longer accepts None as a healthy row. The new tests fail on `038a071bd` for the reported reasons; CPU suites 451 passed; the reviewer's probe completes every stream.
         - **Design reread after two review rounds (11-18): the waiting queue is the wrong fix.** The arena's premise (`log_cuda_graph_coverage`: slots at least the engine's running bound) is false: a stream holds its row from its first decode to its last, after its engine slot frees, so the vocoder holds up to every admitted request, which the coordinator caps at running plus queued (128). `codec_state_slots` was a constant 64, not derived from anything (`running_stream_count` only feeds the warning). "Arena full" was a sizing defect handled as scarcity: the queue added 157 vocoder lines, a blocking resource across four threads, and every review found a transition it missed.
           - **Measured (`arena128`, main `2a66cb083` with `--vocoder.factory.codec_state_slots 128` against #4077 `dade67035`, seeds 0 and 1, 120 s):** completion 100 / 100 / 88.1-88.4 % (queue) against 100 / 100 / 90.4-90.5 % (arena) at 60 / 70 / 80 req/s; underrun requests 28 against 23 over the six readings; first byte p50 at 70 req/s 174 / 216 → 62 / 86 ms, at 80 about 35 ms lower; end-to-end p50 135 to 155 ms lower at 70; no arena-full fallback in either seed. Arena memory 350.5 → 701.1 MiB (stream and whole-request rows both double).
           - **Fix `33bde3fa9` (`fix/qwen3-tts-codec-arena-holds-admitted-streams`, from upstream main):** `stage_factory_kwargs("vocoder")` derives `stream_capacity` (running plus queued, from the engine overrides or the admission defaults the coordinator cap reads, times the engine replicas when the vocoder has its own process) and passes it as `codec_state_slots` (an operator's `factory.codec_state_slots` still wins) and to the coverage warning, which `running_stream_count` becomes. Test: the default arena equals `resolve_coordinator_max_in_flight`; it and the updated config tests fail on main. CPU suites 577 passed.
         - Found while auditing, not this PR's: on main, a stream with nothing scheduled whose done arrives after decode was disabled is finished by `decode_delta`, whose `decode_incremental_eager` has no disabled-decode guard (only `launch_decode_plans` and the whole-request planner check the flag).
         - **#4077 now carries the sizing change (11-19, `ed1700380`, title "Size the codec state arena to the server's in-flight cap", body `PR_CODEC_ARENA_SIZE_BODY.md`).** An independent review (Fable, `tasks/qwen3_tts_stack_review_20261119/REVIEW.md`) approved replacing the queue after two fixes, then approved the delta:
           - The vocoder's slots and the startup check's cap are the coordinator's own `resolve_coordinator_max_in_flight`, moved with `engine_stage_capacity` to `config/topology.py`. The first version read the engine overrides itself, a second formula that disagreed with the coordinator's for factory-path overrides and an unbounded queue.
           - `create_vocoder_executor` requires `codec_state_slots` and `max_in_flight`, and refuses an uncapped server (`max_queued_requests` none) without explicit slots. With slots it serves and warns.
           - Every vocoder replica takes the whole cap: binding is round-robin with no cap per replica, so a shared-process replica's tail streams are bounded only by the total. Replicated layouts pay rows per replica, 1.40 GiB at two replicas.
           - Whole-request rows stay a separate equal set (main's contract: stream load never changes a whole request's audio).
           - Measured (one H100, each arm alone, seeds 1 and 2): 60 req/s 1.0 / 2.1 → 100 / 100 %, 70 req/s 88.0 / 89.9 → 100 / 100 %, 80 req/s 76.5 / 77.5 → 95.4 / 95.1 %. Main's arena is full (64 of 64) at every rate, with 1,183 / 1,397 left-context decodes at 60 req/s. The branch's sampled peak is 57 to 66 held rows and it never falls back: steady use is near 64, and main collapses on the first overflow past it.
           - 54 seeded requests byte-identical to main; KV pool 553,996 → 551,255 tokens. 128 clients dropping after the first chunk and streaming again: no acquire found the arena full on the sizing head or the waiting branch.
           - Not run: a replicated layout, the ASR cascade profile, and normal load on the final tree (the earlier pair measured the same 128-row arena).
         - **Stack on the sizing head (11-19, one H100, each arm alone):** coordinator waiting `fix/qwen3-tts-admission-waits-on-arena` `23fa9ea59` keeps its trade (no throughput or underrun change at 80 and 100 req/s, first byte p50 0.8 → 4.2 s, bursts of 384 absorbed); the bound is the user's call, and Fable suggests the disconnect watch go out as its own PR. Opening `test/qwen3-tts-opening-on-arena`: audible first audio at 60 req/s 97 → 29 ms and leading silence 90 → 10 ms; its second-chunk margin is 5 to 7 ms thinner under load because main's chunk 2 includes the talker's fast first gap after prefill (10 to 11 ms against 16 to 18 ms for later frames at 80 req/s), measured per frame with `frame_probe`; no underrun increase; the trade is the user's.
   - **Review of the held branches (11-18), rebuilt on upstream main `2a66cb083` (no Qwen3-TTS commit since `bac76771a`):**
     - **Prompt mode, defect found:** `resolve_stream_codec_output` falls back to `not non_streaming_mode`, so once the speech API forwards the field, a streamed CustomVoice or VoiceDesign request sending the official default `true` loses codec streaming (`stream_output_builder` returns nothing, audio arrives at the end). Nari's client sends `false`, so the bar never showed it, and the branch's test only tried `false`. On main the field is dropped (pydantic ignores it). Fix `0e87276ba` on `fix/qwen3-tts-prompt-mode-only`: only the raw `params` hatch from #1852 still turns streaming off; the speech API's field, carried in `tts_params`, is the prompt mode alone. Test: both values on CustomVoice, VoiceDesign and Base keep streaming and set the mode. `7d46fdd0d` gives the SeedTTS client `--non-streaming-mode` for the WER gate. Kit `prompt_mode_serving.py` checks every value streamed and whole on all three checkpoints, with seeded hashes.
       - **Served (`prompt_new`, `prompt_new_vd`, `prompt_old`):** on the fix every value streams on Base, CustomVoice and VoiceDesign (first byte 20 to 70 ms of a 0.5 s request); whole requests repeat the absent value's bytes for the task default and differ between true and false, so the mode reaches the model. On the old branch CustomVoice with true first-bytes at the end of the request (0.6 to 1.3 s). Streamed bytes do not repeat across identical seeded requests (chunking follows timing), so identity is read on whole requests only.
       - **Full SeedTTS EN, CustomVoice, both orders (`prompt_wer`, upstream `2a66cb083` true against the fix with false):** WER corpus 1.74 / 1.45 → 2.38 / 1.99 %, below 50 1.42 / 1.42 → 1.68 / 1.62 %, audio 4.66 / 4.69 → 4.87 / 4.93 s; first audio equal (c1 13.3 against 13.25 ms), c64 req/s -5.5 % from the longer audio.
       - Our false prompt and its per-step text match official `qwen_tts` (`generate`: first text token plus the last codec-prefix embedding, trailing rows from token 4 plus tts_eos; `forward` adds `trailing_text_hidden[:, generation_step]` from step 0, then tts_pad; ours: `finish_text_prompt`, then one `pending_text_queue` row per decode in `write_feedback_buffers`). Official calls false a simulation of streaming text input. So the WER and length cost is the mode's, the branch makes the field mean what the official API means, and the default is unchanged.
     - **Opening:** `fix/qwen3-tts-opening-load-independent` `b45d01067`. The branch's test asserted flags; it now latches at 65 live streams and checks the decoded first chunk. Removing the gate makes what a client hears independent of server load.
       - **Past the knee, on the slot fix (`opening_overload`, `b43fe50c7` against `038a071bd`, seeds 0 and 1, 120 s):** audible first audio p50 at 60 / 70 / 80 req/s 98 / 552 / 950 → 30 / 106 / 854 ms (seed 0) and 97 / 269 / 911 → 30 / 52 / 816 ms (seed 1), leading silence p95 90 → 10 ms, completion equal or better. First byte p50 at 60 req/s +8 ms (the extra first-chunk frame; that byte was silence).
       - Underrun requests 7 / 4 / 2 → 6 / 0 / 0 (seed 0) and 1 / 5 / 0 → 10 / 12 / 0 (seed 1). They cluster at single seconds hitting both arms at once (host-level stalls), at 80 and 240 ms after first playable.
       - **Opening margin from the client's chunk events:** at 60 req/s the second-chunk margin (first chunk's media end minus the second chunk's arrival) is equal on both arms (p1 / p5 / p50 about 34 / 44 / 60 ms). At 70 req/s, vocoder-bound, the branch's is about 6 ms thinner (p50 58.4 → 51.7 and 58.0 → 53.1, p1 37.6 → 28.6 and 33.9 → 28.2), third chunk 3 to 5 ms thinner. That is #1901's continuity cost of the extra first-chunk frame under vocoder load. Open: where the 6 ms is added (initial worker batch time, follow-up deadline order, or talker step), so the branch is not regression-free yet.
     - **First chunk:** `perf/qwen3-tts-first-chunk-no-wait-v2` `2f52ca2b0`, code unchanged apart from a one-line note. Held: its c64 RTF lean is the vocoder graphs overlapping the talker's, fixed by scheduling vocoder work around the talker step first.
   - **Rebuilt on main `eabad7188` (11-21), each in final form, host-221 GPUs [4 5]; results in `BRANCH_RESULTS.md`, bodies `PR_PROMPT_MODE_BODY.md` and `PR_OPENING_AT_ANY_LOAD_BODY.md`:**
     - `fix/qwen3-tts-request-prompt-mode` `2e039324e` (tree `3785981af`). Rechecked against official `qwen_tts` (`qwen3_tts_model.py` defaults, `modeling_qwen3_tts.py` prompt assembly): our false prompt is `finish_text_prompt`'s branch that Base x-vector already runs. Every entry reaches it (HTTP, batch and WebSocket through `model_dump`; the raw `params` switch kept for codec streaming). The bar's false-mode run kept the Ryan/English trim (leading silence p50 0 ms over 136 requests). The native MLX server ignores the field, now stated in `platforms.md`. Not a speed PR: c1 first audio equal in the 11-18 pair, and the false mode's WER cost is official's mode.
       - **Held (11-22):** Nari's client, the bar's, sends `non_streaming_mode: false`, so the branch moves the bar's Ryan requests to the false prompt: full-corpus WER 1.74 / 1.45 → 2.38 / 1.99 %, c1 first audio unchanged. No gain toward the bar. The bar's 1 req/s audible p50 -2.7 ms on `e72d22744` did not repeat in the full SeedTTS pair.
     - `fix/qwen3-tts-trim-opening-at-any-load` `2245d379f` (tree `69d129890`). #1901 set the 24-stream limit from a September 20 req/s run near that server's capacity, and from a CI stage 4 first-byte gate. Stage 4 now runs Higgs, and the Qwen3-TTS CI client sends no language, so CI never reaches the trim. The bar numbers on `bac76771a` stand (same code). The second-chunk margin cost under vocoder load (5 to 7 ms, no underrun increase) is accepted.
       - **Opened as #4487 (11-22)** at `e0aa2885a` (tree `90c88252a`), main `dfb6b43b3` merged in (#4077 merged, one signature line in `stages.py`). Changed lines identical to `2245d379f`'s. Main's own bar runs: 40 req/s holds 19.5 to 20.1 requests in flight on average and 41 to 42 at peak, about 1 in 5 requests opening past 24 live streams.
       - **Review `tasks/pr4487_e0aa2885/REVIEW.md` (11-27), all three findings confirmed in code; fix on `dev/qwen3-tts-opening-width-latch` `cc8f927c3` (tree `e4e5228de`), not yet on the PR branch:** P0, the payload latch reset the bumped first-chunk width when it landed after the first chunk and before the first decode (a break of #1286's message-order rule that #1901's bump introduced, on main at any count of 24 or fewer); fixed by setting the width from the payload only while `total_frames == 0` (`7e69fe193`), the first chunk's metadata already carrying the request's override. P4, the any-count test now goes through the chunk path and the first decode queue in both orders (`cc8f927c3`). P2, the removed key stays refused at startup, with a migration line in the body. Box results in `BRANCH_RESULTS.md` (node-radixark-16-0000, H200, GPU 0): burst 16 silent openings to 0, capacity inside the same-node A/A band, every-request-eligible closed loop with equal throughput and RTF, seeded byte identity with main, 0.6B kept eligible (95.4 % of first frames pass the guard, speech 76 ms sooner). Body rewritten in `PR_OPENING_AT_ANY_LOAD_BODY.md`. Follow-up, not this PR: the payload's width write is redundant in production and could be deleted with #1286's four payload-first tests.
       - **Fable 5.2 high review and bisect (11-27):** the limit removal costs first byte for eligible requests above 24 live streams (c32 p50 +9.3, c64 +13.3 ms, p90 +14.6 and +20.2; audible 64 to 68 ms sooner), almost all the talker's step for frame 2, not the decode; no vocoder change recovers it. **#4487 converted to the width guard alone (11-27, the user's decision)** at `d2bf60796` (tree `0964aaa97`) by commits on top (no force push): limit restored exactly as main, guard test, comment. The limit removal (`2245d379f`) is held until an origin change keeps first byte: 1.7B's withheld first frame is one constant 16-code vector (1,088 of 1,088), so the engine could feed it in at prefill and emit frame 2 from the prefill. Unverified: exact step-input reconstruction, seeded outputs, WER and SIM. 0.6B does not qualify (1,086 distinct first frames).
       - **Re-review `tasks/pr4487_d2bf6079/REVIEW.md` (11-29), both findings addressed at `92f366fee` (tree `1d778b411`):** P2, a payload without a requested width re-resolved the configured default and clamped a legacy `initial_chunk_frames` above `stream_stride` to the stride only when it landed first (pre-existing on main in more orders); the payload now sets the width only when the request names one (`02db17d87`), so the configured width holds in every order, as main ran it for every request whose payload landed after its first decode and as the startup graphs are captured. Clamping at construction was rejected: it changes main's dominant behaviour for that setting. P4, the late-payload test now uses an explicit width of 4 and the real stream adapter (`92f366fee`), which is the case that reaches the guard and the only test of the adapter carrying the override, the one carrier in production. Deleting the payload's width write stays a follow-up: #1286's four payload-first tests carry the override on the payload only and would need it on the chunk.
       - **Deletion folded into #4487 (11-29, the user's word after asking why a follow-up would remove the PR's own lines):** listing the deletion as a follow-up broke split-prs-only-by-mechanism for two rounds; the guard and the condition fenced a writer with no production path. Verified in code before the edit: one producer (`make_qwen3_tts_scheduler_adapters`, no Qwen3-TTS session bridge, the MLX native server is a separate binary), the width written on the first chunk whenever the request names one, every transport keeping metadata except device events (`strip_process_local_metadata`), `fallback_full_decode` ignoring the stream state, SGLang's output streamer reading `stream_interval` from the request's own `sampling_params` with the finish path never re-deriving it. `e64945d02` (tree `bc73ef2d5`) deletes the write and moves the four tests' width onto the first chunk. Box results in `BRANCH_RESULTS.md`; SeedTTS A/B run on this head (full protocol by habit; the user asked why, and the A/B runs `--cells stream_c16 stream_c64` from now on). Pushed to #4487 as a fast-forward at `e64945d02`, body updated; the PR's code against main is now the payload branch's width write removed and a one-line note. Box results in `BRANCH_RESULTS.md`.
     - The disconnect watch is not a PR on its own: its saving scales with open connections, which main caps at 128 (0.06 core at 100 req/s, no served change). It stays with coordinator waiting, which waited for #4077 (merged by 11-22, so it can now be rebuilt on main).
4. c64 decode, by GIL share. Each is a host-only change, so seeded outputs must stay byte-identical. Gate on c16 and c64 RTF and throughput.
   1. The talker scheduler's per-row Python: `write_feedback_buffers` re-gathers rows of last step's batched `output_embeds`, and `post_process_outputs` and `finalize` also loop over rows.
   2. Stream messages from engine to vocoder: one per request a step on both sides. This is `OmniScheduler`'s shared path, so other models must keep main's behaviour.
   3. The vocoder's follow-up planning: `launch_decode_plans` per batch of 8 streams.
   4. Then the predictor at c64 (4.22 ms a step, no custom backend covers it).
