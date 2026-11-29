#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_l, no server up: where the copy arm's serial audio time goes. q1129_i: dev2 limit 8
# drains 161 to 164 audio requests a second, limit 8 with no copies 188 to 189, main 186 to 189; a copy adds 56 tracked
# objects (garbage collection unchanged). Three interleaved rounds of main, dev2 limit 8 and dev2 limit 8 without
# copies, each timing a request's preprocess call, HF processor call and audio loads (serial_stage_rate.py --time-calls).
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D2=/workspace/dev2
CPUS=56-111,168-223
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
rate() {
  local name=$1 tree=$2; shift 2
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=8 taskset -c $CPUS python3 $K/serial_stage_rate.py --out $O/rate4/$name.json --time-calls "$@") \
    > $O/rate4/$name.log 2>&1
  log "rate4 $name rc $? $(grep -E '^\{' $O/rate4/$name.log | python3 -c 'import json,sys; d=json.loads(sys.stdin.read())["audio"]; print(round(d["requests_per_second"],1), "process", d["process_ms_per_request"], "processor", d["processor_ms_per_request"], "audio load", d["audio_load_ms_per_request"])')"
}
until grep -q "q1129_l done" $O/queue.log; do sleep 30; done
log "q1129_m start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
log "kit $(git -C /workspace/kit log --oneline -1)"
mkdir -p $O/rate4
for round in 1 2 3; do
  rate main_$round $M
  rate lane_$round $D2 --limit 8
  rate lane_nocopy_$round $D2 --limit 8 --copies 0
done
log "q1129_m done"
