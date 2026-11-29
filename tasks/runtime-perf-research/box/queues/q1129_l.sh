#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_k, no server up: whether the processor copies slow the serial audio path through
# garbage collection, and whether a served stage, whose heap the launcher freezes after warmup (freeze_serving_gc), keeps
# that cost. q1129_i read lane 162.6 against lane without copies 188.2 and main 187.6 audio requests a second (CPU only).
# Three interleaved rounds of main, dev2 limit 8 and dev2 limit 8 with the heap collected and frozen after the first
# pass (serial_stage_rate.py --freeze), each with its garbage collection pauses per generation.
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D2=/workspace/dev2
CPUS=56-111,168-223
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
rate() {
  local name=$1 tree=$2; shift 2
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=8 taskset -c $CPUS python3 $K/serial_stage_rate.py --out $O/rate3/$name.json "$@") \
    > $O/rate3/$name.log 2>&1
  log "rate3 $name rc $? $(grep -E '^\{' $O/rate3/$name.log | python3 -c 'import json,sys; d=json.loads(sys.stdin.read())["audio"]; print(round(d["requests_per_second"],1), round(d["cpu_ms_per_request"],2), "gc", d["gc_count"], d["gc_ms"])')"
}
until grep -q "q1129_k done" $O/queue.log; do sleep 30; done
log "q1129_l start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
log "kit $(git -C /workspace/kit log --oneline -1)"
mkdir -p $O/rate3
for round in 1 2 3; do
  rate main_$round $M
  rate lane_$round $D2 --limit 8
  rate lane_frozen_$round $D2 --limit 8 --freeze
done
log "q1129_l done"
