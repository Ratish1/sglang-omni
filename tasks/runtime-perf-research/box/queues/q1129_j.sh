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
# j3: py-spy (100 Hz, running threads) on every serving process 8 s into MMSU c64, dev limit 8 on card 0 and dev limit 0
# on card 1 at the same time, baseline.py's pyspy pass.
CONTEXT_32K="--preprocessing.factory.max_seq_len 32768 --thinker.factory.max_seq_len 32768"
j3() {
  local name=$1 card=$2 limit=$3 cpus=$4
  taskset -c $cpus python3 $K/baseline.py --tree $D --model omni_colocated --card $card --port $((21800 + 4000 * card)) \
    --out $O/j3/$name --bench mmsu --loads 64 --passes warm,pyspy --pyspy-delay 8 --pyspy-seconds 20 \
    --serve-extra "$CONTEXT_32K $LIMIT $limit" > $O/j3/$name.driver.log 2>&1
}
mkdir -p $O/j3
j3 lane 0 8 0-55,112-167 &
j3 zero 1 0 56-111,168-223 &
wait
log "j3 done"
log "q1129_j done"
