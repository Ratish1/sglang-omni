#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_f, no server up: which part of the video lane slows the serial audio path. q1129_g
# read audio drain rates of main 188.5 / 188.8, dev2 limit 0 190.2 / 189.3 and dev2 limit 8 187.4 / 159.0 requests a
# second (CPU only, outputs identical). Four interleaved rounds of main, dev2 limit 8, dev2 limit 8 with no processor
# copies and dev2 limit 0 (serial_stage_rate.py), then one py-spy recording (all threads, idle included) each of dev2
# limit 8 and dev2 limit 0.
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D2=/workspace/dev2
CPUS=56-111,168-223
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
rate() {
  local name=$1 tree=$2; shift 2
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=8 taskset -c $CPUS python3 $K/serial_stage_rate.py --out $O/rate2/$name.json "$@") \
    > $O/rate2/$name.log 2>&1
  log "rate2 $name rc $? $(grep -E '^\{' $O/rate2/$name.log | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(round(d["audio"]["requests_per_second"],1), round(d["audio"]["cpu_ms_per_request"],2))')"
}
until grep -q "q1129_f done" $O/queue.log; do sleep 30; done
log "q1129_i start"
mkdir -p $O/rate2
for round in 1 2 3 4; do
  rate main_$round $M
  rate lane_$round $D2 --limit 8
  rate lane_nocopy_$round $D2 --limit 8 --copies 0
  rate zero_$round $D2 --limit 0
done
for arm in lane zero; do
  limit=8
  [ $arm = zero ] && limit=0
  (cd $D2 && PYTHONPATH=$D2 OMP_NUM_THREADS=8 taskset -c $CPUS py-spy record --rate 200 --threads --idle --format raw \
    --output $O/rate2/pyspy_$arm.txt -- python3 $K/serial_stage_rate.py --out $O/rate2/pyspy_$arm.json --limit $limit) \
    > $O/rate2/pyspy_$arm.log 2>&1
  log "rate2 pyspy $arm rc $?"
done
log "q1129_i done"
