#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_a: does SGLang's prefill decode interval close the speech underruns q1129_a traced
# to the thinker's video prefill steps (a streaming row gets one text token per thinker step, the talker one codec
# frame of 80 ms per text token)? H20 bytes, speech c16 closed loop beside 8 looping videos, traced, through
# verify_pair.py (also the loop's first run before the matrices). c1: main and dev, both with interval 4, swapped.
# c2: dev with interval 2 against dev with interval 8.
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D=/workspace/dev
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
export OMNI_HOP_PROBE_TALKER_BATCHES=1
export OMNI_HOP_PROBE_THINKER_STEPS=1
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_a done" $O/queue.log; do sleep 30; done
log "q1129_c start"
INTERVAL="--thinker.engine.prefill_decode_interval"
python3 $K/verify_pair.py --out $O/c1 --arm main=$M --arm dev=$D --preset colocated_h20 --probe \
  --extra "main=$INTERVAL 4" --extra "dev=$INTERVAL 4" --cells warm,speech_closed_beside_videos
log "c1 done $(grep 'streams underrun' $O/c1/report.txt | tr -s ' ')"
python3 $K/verify_pair.py --out $O/c2 --arm two=$D --arm eight=$D --preset colocated_h20 --probe --blocks 1 \
  --extra "two=$INTERVAL 2" --extra "eight=$INTERVAL 8" --cells warm,speech_closed_beside_videos
log "c2 done $(grep 'streams underrun' $O/c2/report.txt | tr -s ' ')"
for run in c1 c2; do
  (cd $K && python3 long_gaps.py --cell speech_closed_beside_videos --min-ms 600 $O/$run/b*_*) >> $O/long_gaps_$run.txt 2>&1
done
log "q1129_c done"
