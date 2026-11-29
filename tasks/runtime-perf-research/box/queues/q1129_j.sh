#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_i: the served side of the MMSU c64 row. j1 main against dev with limit 0 (main's
# stage on the PR's preprocessor), j2 dev with limit 8 against dev with limit 0, MMSU c64 alone on the colocated H200
# config, same-time pairs swapped (verify_pair.py).
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D=/workspace/dev
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_i done" $O/queue.log; do sleep 30; done
log "q1129_j start"
LIMIT="--preprocessing.factory.max_running_video_requests"
python3 $K/verify_pair.py --out $O/j1 --arm main=$M --arm zero=$D --extra "zero=$LIMIT 0" --preset colocated \
  --cells warm,mmsu_c64
log "j1 done $(grep 'mmsu: QPS' $O/j1/report.txt | tr -s ' ')"
python3 $K/verify_pair.py --out $O/j2 --arm zero=$D --arm lane=$D --extra "zero=$LIMIT 0" --preset colocated \
  --cells warm,mmsu_c64
log "j2 done $(grep 'mmsu: QPS' $O/j2/report.txt | tr -s ' ')"
log "q1129_j done"
