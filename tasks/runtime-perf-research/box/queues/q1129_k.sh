#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_j: what the underruns left on the stack wait for. e3 read main 3718a9855 against
# stack 67b412e5b (the PR with the thinker deferral) on the H20 loop at 2 / 8 against 8 / 7 underrun streams. Traced
# pair (hop probe talker batches, row waits, thinker steps), speech c16 closed loop beside 8 looping videos, one block,
# then long_gaps.py on both arms.
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main S=/workspace/stack
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
export OMNI_HOP_PROBE_TALKER_BATCHES=1
export OMNI_HOP_PROBE_THINKER_STEPS=1
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_j done" $O/queue.log; do sleep 30; done
log "q1129_k start"
python3 $K/verify_pair.py --out $O/k1 --arm main=$M --arm stack=$S --preset colocated_h20 --probe --blocks 1 \
  --cells warm,speech_closed_beside_videos
(cd $K && python3 long_gaps.py --cell speech_closed_beside_videos --min-ms 600 $O/k1/b1_main $O/k1/b1_stack) > $O/k1/long_gaps.txt 2>&1
log "k1 done $(grep 'streams underrun' $O/k1/report.txt | tr -s ' ')"
log "q1129_k done"
