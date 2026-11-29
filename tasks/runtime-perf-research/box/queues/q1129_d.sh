#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_c: the other way to keep a streaming row's text at realtime through video prefill,
# a smaller thinker prefill chunk (2048 tokens, about one 80 ms codec frame at the measured 27 prefill tokens a ms of a
# mixed 8192-token step), so each mixed step stays near a frame without decode-only rounds. H20 bytes, speech c16
# closed loop beside 8 looping videos, traced, main and dev both with the chunk, swapped.
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D=/workspace/dev
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
export OMNI_HOP_PROBE_TALKER_BATCHES=1
export OMNI_HOP_PROBE_THINKER_STEPS=1
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_c done" $O/queue.log; do sleep 30; done
log "q1129_d start"
CHUNK="--thinker.engine.chunked_prefill_size 2048"
python3 $K/verify_pair.py --out $O/d1 --arm main=$M --arm dev=$D --preset colocated_h20 --probe \
  --extra "main=$CHUNK" --extra "dev=$CHUNK" --cells warm,speech_closed_beside_videos
log "d1 done $(grep 'streams underrun' $O/d1/report.txt | tr -s ' ')"
(cd $K && python3 long_gaps.py --cell speech_closed_beside_videos --min-ms 600 $O/d1/b*_*) >> $O/long_gaps_d1.txt 2>&1
log "q1129_d done"
