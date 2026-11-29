#!/usr/bin/env bash
# 11-29 second lease, node-0001, after setup_1129c, no server up: dev4's OpenMP bound at the stage CPU counts this box
# gives. Both cards sit on NUMA node 0, so a server pinned to its card's socket gets half of it (56 CPUs), where
# frame_intraop_threads leaves the frame threads no team (the request thread and the 8 media decode threads may hold
# 63 workers), and a lone video's HF processor call runs on one thread against main's 8. The CPU drain, heap frozen,
# 16 Video-MME CI videos at once then 8 one at a time, then the audio, image and speech passes: main, dev3 95ae8f0be (the
# PR head's lane teams) and dev4 8650951d9 at limit 8, two rounds, on 56 CPUs (half of node 0) and on 112 (node 1) at
# once.
set -u
O=/data/v1129b
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D3=/workspace/dev3 D4=/workspace/dev4
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "setup done" $O/queue.log; do sleep 15; done
log "q1129_r start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
cd /workspace/sglang-omni
git worktree add -q --detach $D3 95ae8f0be326f7c702970405380e2f0a94673a9c
log "kit $(git -C /workspace/kit log --oneline -1) dev3 $(git -C $D3 rev-parse --short HEAD) $(git -C $D3 rev-parse --short=12 HEAD:sglang_omni)"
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
print(round(audio["requests_per_second"], 1), "processor", audio["processor_ms_per_request"], "sleeps a request",
      round(serial["voluntary"] / audio["requests"], 1), "videos a second", round(record["warm_videos"]["requests_per_second"], 2),
      "lone video ms", lone["median_ms"], lone["mean_ms"], "lone processor ms", lone["processor_ms_per_request"],
      "image", round(record["modalities"]["image"]["requests_per_second"], 1),
      "speech", round(record["modalities"]["speech"]["requests_per_second"], 1))' $O/$out/$name.json 2>&1 | tail -1)"
}
layout() {
  local out=$1 cpus=$2
  mkdir -p $O/$out
  for round in 1 2; do
    rate $out $cpus main_$round $M
    rate $out $cpus dev3_$round $D3 --limit 8
    rate $out $cpus dev4_$round $D4 --limit 8
  done
}
layout c56 0-27,112-139 &
layout c112 56-111,168-223
wait
log "q1129_r done"
