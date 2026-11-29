#!/usr/bin/env bash
# 11-29 second lease, node-0001, after q1129_u, no server up: main against dev5 at 56 CPUs again, with the two arms held
# to the same phase. In q1129_s the arms of a node 0 pair share one socket's L3, memory bandwidth and turbo, and dev5
# runs its videos about three times faster than main, so its audio read pass ran beside main's video and image work;
# the pairs whose arms keep the same phases (dev3 against dev5, dev5 with and without videos) show no such lean, and the
# node 0 against node 1 pairs put dev5 at or above main. Each arm now waits for the other before its videos, its lone
# videos and every modality's drain (serial_stage_rate.py --align).
set -u
O=/data/v1129b
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D5=/workspace/dev5
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_u done" $O/queue.log; do sleep 15; done
log "q1129_v start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
log "kit $(git -C /workspace/kit log --oneline -1)"
rate() {
  local out=$1 cpus=$2 name=$3 align=$4 tree=$5; shift 5
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=8 taskset -c $cpus python3 $K/serial_stage_rate.py \
    --out $O/$out/$name.json --freeze --time-calls --thread-stats --warm-videos 16 --lone-videos 8 --align $align "$@") \
    > $O/$out/$name.log 2>&1
  log "$out $name rc $? $(python3 -c '
import json, sys
record = json.load(open(sys.argv[1]))
audio = record["modalities"]["audio"]
serial = audio["threads"].get("native:stage-serial", {"threads": 0, "voluntary": 0, "involuntary": 0})
print(round(audio["requests_per_second"], 1), "process", audio["process_ms_per_request"], "processor",
      audio["processor_ms_per_request"], "sleeps a request", round(serial["voluntary"] / audio["requests"], 1),
      "videos a second", round(record["warm_videos"]["requests_per_second"], 2), "lone video ms",
      record["lone_videos"]["median_ms"], "image", round(record["modalities"]["image"]["requests_per_second"], 1),
      "speech", round(record["modalities"]["speech"]["requests_per_second"], 1))' $O/$out/$name.json 2>&1 | tail -1)"
}
out=v_c56_main_dev5
mkdir -p $O/$out
for block in 1 2; do
  if [ $block = 1 ]; then a_arm=main a_tree="$M" b_arm=dev5 b_tree="$D5 --limit 8"; else a_arm=dev5 a_tree="$D5 --limit 8" b_arm=main b_tree="$M"; fi
  rate $out 0-27,112-139 ${a_arm}_b${block}_a $O/$out/align_b$block $a_tree &
  rate $out 28-55,140-167 ${b_arm}_b${block}_b $O/$out/align_b$block $b_tree
  wait
done
log "q1129_v done"
