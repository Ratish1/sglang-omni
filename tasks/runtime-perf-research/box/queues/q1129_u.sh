#!/usr/bin/env bash
# 11-29 second lease, node-0001, after q1129_t2's served band (q1129_t2 is stopped there), no server up: what costs
# dev5's serial path 14 to 18 % at 56 CPUs (main against main on the same halves at once: within 1 %), and whether
# media teams from the CPUs the frame threads leave recover the concurrent video rate the PR head keeps at 112 CPUs
# (5 to 12 % in both blocks). Same-time pairs, swapped:
#   P1  56 CPUs: dev5 after videos against dev5 with no video sent (the lane's teams never start)
#   P2  56 CPUs: dev5 (frame teams of 7, 56 OpenMP threads) against frame teams of 6 (48)
#   P3  112 CPUs: dev5 (media threads on one torch thread) against media teams of 7 (112 OpenMP threads)
set -u
O=/data/v1129b
K=/workspace/kit/tasks/runtime-perf-research/box
D5=/workspace/dev5
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
log "q1129_u start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
log "kit $(git -C /workspace/kit log --oneline -1)"
rate() {
  local out=$1 cpus=$2 name=$3; shift 3
  (cd $D5 && PYTHONPATH=$D5 OMP_NUM_THREADS=8 taskset -c $cpus python3 $K/serial_stage_rate.py \
    --out $O/$out/$name.json --freeze --time-calls --thread-stats --warm-videos 16 --lone-videos 8 --limit 8 "$@") \
    > $O/$out/$name.log 2>&1
  log "$out $name rc $? $(python3 -c '
import json, sys
record = json.load(open(sys.argv[1]))
audio = record["modalities"]["audio"]
serial = audio["threads"].get("native:stage-serial", {"threads": 0, "voluntary": 0, "involuntary": 0})
native = sum(group["threads"] for name, group in audio["threads"].items() if name.startswith("native:"))
warm, lone = record["warm_videos"], record["lone_videos"]
print(round(audio["requests_per_second"], 1), "cpu ms", round(audio["cpu_ms_per_request"], 1), "processor",
      audio["processor_ms_per_request"], "sleeps a request", round(serial["voluntary"] / audio["requests"], 1),
      "preempted", serial["involuntary"], "native threads", native,
      "videos a second", None if warm is None else round(warm["requests_per_second"], 2),
      "lone video ms", None if lone is None else lone["median_ms"],
      "image", round(record["modalities"]["image"]["requests_per_second"], 1),
      "speech", round(record["modalities"]["speech"]["requests_per_second"], 1))' $O/$out/$name.json 2>&1 | tail -1)"
}
pair() {
  local out=$1 cpus_a=$2 cpus_b=$3 first=$4 first_args=$5 second=$6 second_args=$7
  mkdir -p $O/$out
  for block in 1 2; do
    if [ $block = 1 ]; then
      rate $out $cpus_a ${first}_b1_a $first_args &
      rate $out $cpus_b ${second}_b1_b $second_args
    else
      rate $out $cpus_a ${second}_b2_a $second_args &
      rate $out $cpus_b ${first}_b2_b $first_args
    fi
    wait
  done
}
pair p1_c56 0-27,112-139 28-55,140-167 dev5 "" novideo "--warm-videos 0 --lone-videos 0"
pair p2_c56 0-27,112-139 28-55,140-167 dev5 "" frames6 "--pool-intraop prep-frames=6"
pair p3_c112 0-55,112-167 56-111,168-223 dev5 "" media7 "--pool-intraop prep-media=7"
log "q1129_u done"
