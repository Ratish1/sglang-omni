#!/usr/bin/env bash
# 11-29 second lease, node-0001, no server up (q1129_w stopped after its lane pair): the preprocessing stage as every
# non-colocated Qwen3-Omni launch runs it. Qwen3OmniBasePipelineConfig.resolved_stage_env_defaults sets the stage's
# OMP_NUM_THREADS to effective_cpu_count(), and patched_spawn_env caps it at the process's CPU affinity, so the serial
# thread's team holds every CPU (T = C). There the PR head's lane adds frame and media teams of C / 8 (about 320 OpenMP
# threads for 112 CPUs, libgomp's throttle), and dev6's budget leaves the lane teams of one (a lone video's HF processor
# call on one thread against main's 112). Same-time pairs, node 0 against node 1, 112 CPUs each, phases aligned, swapped:
# at OMP_NUM_THREADS 8 (the colocated form) dev3 against dev6 (q1129_w's lane pair), then at 112 main against dev6 and
# dev3 against dev6.
set -u
O=/data/v1129b
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D3=/workspace/dev3 D6=/workspace/dev6
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
log "q1129_x start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
log "kit $(git -C /workspace/kit log --oneline -1)"
rate() {
  local out=$1 cpus=$2 name=$3 align=$4 omp=$5 tree=$6; shift 6
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=$omp taskset -c $cpus python3 $K/serial_stage_rate.py \
    --out $O/$out/$name.json --freeze --time-calls --thread-stats --warm-videos 16 --lone-videos 8 --align $align "$@") \
    > $O/$out/$name.log 2>&1
  log "$out $name rc $? $(python3 -c '
import json, sys
record = json.load(open(sys.argv[1]))
audio = record["modalities"]["audio"]
serial = audio["threads"].get("native:stage-serial", {"threads": 0, "voluntary": 0, "involuntary": 0})
native = sum(group["threads"] for name, group in audio["threads"].items() if name.startswith("native:"))
lone = record["lone_videos"]
print(round(audio["requests_per_second"], 1), "processor", audio["processor_ms_per_request"], "sleeps a request",
      round(serial["voluntary"] / audio["requests"], 1), "native threads", native, "videos a second",
      round(record["warm_videos"]["requests_per_second"], 2), "lone video ms", lone["median_ms"], "lone processor ms",
      round(lone["processor_ms_per_request"], 1), "image", round(record["modalities"]["image"]["requests_per_second"], 1),
      "speech", round(record["modalities"]["speech"]["requests_per_second"], 1))' $O/$out/$name.json 2>&1 | tail -1)"
}
pair() {
  local out=$1 omp=$2 first=$3 first_tree=$4 second=$5 second_tree=$6
  mkdir -p $O/$out
  for block in 1 2; do
    if [ $block = 1 ]; then local a=$first at=$first_tree b=$second bt=$second_tree; else local a=$second at=$second_tree b=$first bt=$first_tree; fi
    rate $out 0-55,112-167 ${a}_b${block}_a $O/$out/align_b$block $omp $at &
    rate $out 56-111,168-223 ${b}_b${block}_b $O/$out/align_b$block $omp $bt
    wait
  done
}
pair x_t8_dev3_dev6 8 dev3 "$D3 --limit 8" dev6 "$D6 --limit 8"
pair x_t112_main_dev6 112 main "$M" dev6 "$D6 --limit 8"
pair x_t112_dev3_dev6 112 dev3 "$D3 --limit 8" dev6 "$D6 --limit 8"
log "q1129_x done"
