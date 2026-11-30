#!/usr/bin/env bash
# 11-29 second lease, node-0001, after q1129_y (served cells on dev7), no server up: dev8 54895e5cc (tree e2c360703ac0).
# q1129_y's pair at the default preprocessing thread count (OMP_NUM_THREADS = the stage's CPUs) put dev7's lone video
# 5 / 18 % behind main (its media threads on one torch thread, its frame teams of 14), while the PR head's frame and media
# teams of 14 matched main there. libgomp's spin cut is all or nothing, and a stage without the lane already passes the
# CPUs once it loads a video, so dev8 lets each lane pool split the CPUs in that case (14 and 14 at 112) and keeps dev6's
# budget otherwise. The served cells run the colocated OMP_NUM_THREADS 8, where dev7 and dev8 size the lane alike.
#   unit   dev8's suites, the config matrix at 112 and 56 CPUs, preprocessing byte identity against main on 112 and 16
#   pair   main against dev8, OMP_NUM_THREADS 112, node 0 against node 1, phases aligned, swapped
set -u
O=/data/v1129b
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D8=/workspace/dev8
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_y done" $O/queue.log; do sleep 15; done
log "q1129_z start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
cd /workspace/sglang-omni
git fetch -q origin dev/qwen3-omni-preprocessing-request-threads
git worktree add -q --detach $D8 54895e5cc59aa00cb2508f033b5bbfc2da133d03
log "kit $(git -C /workspace/kit log --oneline -1) dev8 $(git -C $D8 rev-parse --short HEAD) $(git -C $D8 rev-parse --short=12 HEAD:sglang_omni)"
cd $D8
PYTHONPATH=$D8 python3 -m pytest -q -p no:cacheprovider tests/unit_test/qwen3_omni tests/unit_test/preprocessing \
  tests/unit_test/minicpm_o tests/unit_test/ming_omni tests/unit_test/pipeline/test_runtime_schema.py \
  tests/unit_test/config > $O/unit_dev8.log 2>&1
log "unit dev8 rc $? $(grep -E '[0-9]+ (passed|failed)' $O/unit_dev8.log | tail -1) $(grep -E '^FAILED' $O/unit_dev8.log | head -3 | tr '\n' ' ')"
mkdir -p $O/config_matrix
for layout in c112:56-111,168-223 c56:0-27,112-139; do
  name=${layout%%:*} cpus=${layout#*:}
  PYTHONPATH=$D8 taskset -c $cpus python3 $K/config_matrix.py --tree $D8 --out $O/config_matrix/dev8_$name.json \
    > $O/config_matrix/dev8_$name.log 2>&1
  log "config matrix dev8 $name rc $? $(python3 -c '
import json, sys
rows = json.load(open(sys.argv[1]))
row = rows["examples/configs/qwen3_omni_colocated_h200.yaml"]
errors = sum(1 for value in rows.values() if "error" in value)
print("colocated default: cpus", row.get("stage_cpus"), "intraop", row.get("intraop_threads"), "copies request",
      row.get("request_processor_copies"), "lane", row.get("video_lane_processor_copies"), "| rows", len(rows), "errors", errors)' $O/config_matrix/dev8_$name.json 2>&1 | tail -1)"
done
cd $O
identity() {
  local tree=$1 cpus=$2 threads=$3; shift 3
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=$threads taskset -c $cpus python3 $K/preprocess_shared_identity.py "$@")
}
identity $D8 56-111,168-223 112 --threads 8 --image $O/id.png --out $O/id_dev8.json --against $O/id_main.json \
  > $O/id_dev8.log 2>&1
log "identity dev8 112 cpus rc $? $(grep -E 'differ' $O/id_dev8.log | sed 's/.*: //' | tr '\n' ' ')"
identity $D8 56-63,168-175 8 --threads 8 --image $O/id.png --out $O/id_dev8_16.json --against $O/id_main.json \
  > $O/id_dev8_16.log 2>&1
log "identity dev8 16 cpus rc $? $(grep -E 'differ' $O/id_dev8_16.log | sed 's/.*: //' | tr '\n' ' ')"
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
out=z_t112_main_dev8
mkdir -p $O/$out
for block in 1 2; do
  if [ $block = 1 ]; then a_arm=main a_tree="$M" b_arm=dev8 b_tree="$D8 --limit 8"; else a_arm=dev8 a_tree="$D8 --limit 8" b_arm=main b_tree="$M"; fi
  rate $out 0-55,112-167 ${a_arm}_b${block}_a $O/$out/align_b$block 112 $a_tree &
  rate $out 56-111,168-223 ${b_arm}_b${block}_b $O/$out/align_b$block 112 $b_tree
  wait
done
log "q1129_z done"
