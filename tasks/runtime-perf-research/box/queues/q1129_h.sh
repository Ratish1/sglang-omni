#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_g: where the two rows m1 and m2 found worse in both blocks spend their time, per
# request state and modality (request_states.py over request events and the probe's media records). h1: MMMU 300 at
# c16 beside 8 looping videos on H20 bytes (m2: dev -5.1 % QPS). h2: MMSU c64 alone on the colocated H200 config (m1:
# dev -3.2 % QPS). Main 3718a9855 against dev 9d45b85a8, same-time pairs swapped.
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D=/workspace/dev
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
export OMNI_HOP_PROBE_TALKER_BATCHES=1
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_g done" $O/queue.log; do sleep 30; done
log "q1129_h start"
python3 $K/verify_pair.py --out $O/h1 --arm main=$M --arm dev=$D --preset colocated_h20 --probe --events \
  --cells warm,image_beside_videos
python3 $K/request_states.py --cell image_beside_videos $O/h1 main=b1_main,b2_main dev=b1_dev,b2_dev > $O/h1/states.txt 2>&1
log "h1 done $(grep 'mmmu: QPS' $O/h1/report.txt | tr -s ' ')"
python3 $K/verify_pair.py --out $O/h2 --arm main=$M --arm dev=$D --preset colocated --probe --events \
  --cells warm,mmsu_c64
python3 $K/request_states.py --cell mmsu_c64 $O/h2 main=b1_main,b2_main dev=b1_dev,b2_dev > $O/h2/states.txt 2>&1
log "h2 done $(grep 'mmsu: QPS' $O/h2/report.txt | tr -s ' ')"
log "q1129_h done"
