#!/usr/bin/env bash
# 11-29 second lease, node-0001, no server up: dev5 0bb7d043d (tree 49a4ce774c99), whose frame thread budget counts only
# the teams of the threads running requests without video (8 at 112 CPUs, 7 at 56), against main and dev3 (the PR
# head's lane teams). Other tenants keep 43 of 56 cores busy on each node 0 half and 78 of 112 on node 1 and swing an arm
# run alone by up to 40 %, so every comparison here is a same-time pair on matched CPU sets, then swapped.
#   unit  dev5's touched test files
#   c56   the halves of node 0 (0-27,112-139 and 28-55,140-167): main against dev5, dev3 against dev5
#   c112  node 0 against node 1: main against dev5, dev3 against dev5
# Each arm: CPU drain, heap frozen, 16 Video-MME CI videos at once, 8 one at a time, then the audio, image and speech
# passes, with the serial team's sleeps.
set -u
O=/data/v1129b
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D3=/workspace/dev3 D5=/workspace/dev5
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
log "q1129_s start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
cd /workspace/sglang-omni
git fetch -q origin dev/qwen3-omni-preprocessing-request-threads
git worktree add -q --detach $D5 0bb7d043dc2faeaab7c4ed87448149d9d988f078
log "kit $(git -C /workspace/kit log --oneline -1) dev5 $(git -C $D5 rev-parse --short HEAD) $(git -C $D5 rev-parse --short=12 HEAD:sglang_omni)"
(cd $D5 && PYTHONPATH=$D5 python3 -m pytest -q -p no:cacheprovider tests/unit_test/qwen3_omni/test_pipeline.py \
  tests/unit_test/qwen3_omni/test_preprocessor.py > $O/unit_dev5_touched.log 2>&1)
log "unit dev5 touched rc $? $(grep -E '[0-9]+ (passed|failed)' $O/unit_dev5_touched.log | tail -1) $(grep -E '^FAILED' $O/unit_dev5_touched.log | head -3 | tr '\n' ' ')"
rate() {
  local out=$1 cpus=$2 name=$3 tree=$4; shift 4
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=8 taskset -c $cpus python3 $K/serial_stage_rate.py \
    --out $O/$out/$name.json --freeze --time-calls --thread-stats --warm-videos 16 --lone-videos 8 "$@") \
    > $O/$out/$name.log 2>&1
  log "$out $name rc $? $(python3 -c '
import json, sys
record = json.load(open(sys.argv[1]))
audio = record["modalities"]["audio"]
serial = audio["threads"].get("native:stage-serial", {"threads": 0, "voluntary": 0})
lone = record["lone_videos"]
print(round(audio["requests_per_second"], 1), "sleeps a request", round(serial["voluntary"] / audio["requests"], 1),
      "videos a second", round(record["warm_videos"]["requests_per_second"], 2), "lone video ms", lone["median_ms"],
      "lone processor ms", round(lone["processor_ms_per_request"], 1),
      "image", round(record["modalities"]["image"]["requests_per_second"], 1),
      "speech", round(record["modalities"]["speech"]["requests_per_second"], 1))' $O/$out/$name.json 2>&1 | tail -1)"
}
arm_args() {
  case $1 in main) echo "$M";; dev3) echo "$D3 --limit 8";; dev5) echo "$D5 --limit 8";; esac
}
pair() {
  local out=$1 cpus_a=$2 cpus_b=$3 first=$4 second=$5
  mkdir -p $O/$out
  for block in 1 2; do
    if [ $block = 1 ]; then local on_a=$first on_b=$second; else local on_a=$second on_b=$first; fi
    rate $out $cpus_a ${on_a}_b${block}_a $(arm_args $on_a) &
    rate $out $cpus_b ${on_b}_b${block}_b $(arm_args $on_b)
    wait
  done
}
pair c56 0-27,112-139 28-55,140-167 main dev5
pair c56 0-27,112-139 28-55,140-167 dev3 dev5
pair c112 0-55,112-167 56-111,168-223 main dev5
pair c112 0-55,112-167 56-111,168-223 dev3 dev5
log "q1129_s done"
