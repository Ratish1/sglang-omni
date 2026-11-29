#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_h, no server up: the serial preprocessing drain rate behind m1's MMSU c64 row (dev
# 3.2 % fewer requests a second than main in both blocks, audio only, no video). Main 3718a9855, dev2 18b31e7c0 at the
# default limit 8, and dev2 at limit 0 (main's SimpleScheduler on the PR's preprocessor with no copies), each in a fresh
# process on card 1's socket CPUs with the colocated stage's 8 OpenMP threads, interleaved twice
# (serial_stage_rate.py). The dev arms' outputs are compared with main's request by request.
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D2=/workspace/dev2
CPUS=56-111,168-223
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
rate() {
  local name=$1 tree=$2; shift 2
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=8 taskset -c $CPUS python3 $K/serial_stage_rate.py --out $O/rate/$name.json "$@") \
    > $O/rate/$name.log 2>&1
  log "rate $name rc $? $(grep -v Warning $O/rate/$name.log | grep -E '^\{|differ' | tr '\n' ' ' | cut -c1-600)"
}
until grep -q "q1129_h done" $O/queue.log; do sleep 30; done
log "q1129_g start"
mkdir -p $O/rate
for round in 1 2; do
  rate main$round $M
  rate dev2_8_$round $D2 --limit 8 --against $O/rate/main$round.json
  rate dev2_0_$round $D2 --limit 0 --against $O/rate/main$round.json
done
log "q1129_g done"
