#!/usr/bin/env bash
# 11-29 second lease, node-0001, after q1129_x, no server up: dev7 2d03f0b07 (tree afadcacac8a0). dev6's lane budget
# held the stage within its CPUs alone, which at the default preprocessing thread count (every CPU of the stage, the
# form of every non-colocated launch) gave the frame threads one torch thread: q1129_x, a lone video 1,799 / 1,789 ms
# against main's 530 / 537 ms. A stage without the lane already passes the CPUs there once it loads a video (its request
# thread's team beside its load's on a media decode thread: main throttled, 2,517 sleeps a request), so dev7 lets the lane
# keep within that instead (frame teams of 14, media threads on one at 112 threads); at the colocated 8 it is dev6.
#   pair   main against dev7, OMP_NUM_THREADS 112, node 0 against node 1, phases aligned, swapped
#   unit   dev7's suites, the config matrix at 112 and 56 CPUs, preprocessing byte identity against main on 112 and 16
#   m1     colocated H200 config, 112 CPUs a server: every cell of the first lease's m1
#   m4     the cells the lane's thread budget can move, 56 CPUs a server (the halves of node 0, where both cards sit)
#   m2     the H20 colocated config's bytes, 112 CPUs a server
#   m3     max_concurrency 4 on both arms, 112 CPUs a server
#   rt     the realtime model tests on dev7
# The main against main band of this lease (aa): served MMSU c64 and Video-MME c16 move 11 and 7 % between same-time
# copies of main under the other tenants' load, the GPU-bound speech cells under 1 %.
set -u
O=/data/v1129b
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D7=/workspace/dev7
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_x done" $O/queue.log; do sleep 15; done
log "q1129_y start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
cd /workspace/sglang-omni
git fetch -q origin dev/qwen3-omni-preprocessing-request-threads
git worktree add -q --detach $D7 2d03f0b0760cec3c6d38b73fbb65b9f6b6ae8ca5
log "kit $(git -C /workspace/kit log --oneline -1) dev7 $(git -C $D7 rev-parse --short HEAD) $(git -C $D7 rev-parse --short=12 HEAD:sglang_omni)"
(cd $D7 && PYTHONPATH=$D7 python3 -m pytest -q -p no:cacheprovider tests/unit_test/qwen3_omni/test_pipeline.py \
  > $O/unit_dev7_touched.log 2>&1)
log "unit dev7 touched rc $? $(grep -E '[0-9]+ (passed|failed)' $O/unit_dev7_touched.log | tail -1) $(grep -E '^FAILED' $O/unit_dev7_touched.log | head -3 | tr '\n' ' ')"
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
out=y_t112_main_dev7
mkdir -p $O/$out
for block in 1 2; do
  if [ $block = 1 ]; then a_arm=main a_tree="$M" b_arm=dev7 b_tree="$D7 --limit 8"; else a_arm=dev7 a_tree="$D7 --limit 8" b_arm=main b_tree="$M"; fi
  rate $out 0-55,112-167 ${a_arm}_b${block}_a $O/$out/align_b$block 112 $a_tree &
  rate $out 56-111,168-223 ${b_arm}_b${block}_b $O/$out/align_b$block 112 $b_tree
  wait
done
cd $D7
PYTHONPATH=$D7 python3 -m pytest -q -p no:cacheprovider tests/unit_test/qwen3_omni tests/unit_test/preprocessing \
  tests/unit_test/minicpm_o tests/unit_test/ming_omni tests/unit_test/pipeline/test_runtime_schema.py \
  tests/unit_test/config > $O/unit_dev7.log 2>&1
log "unit dev7 rc $? $(grep -E '[0-9]+ (passed|failed)' $O/unit_dev7.log | tail -1) $(grep -E '^FAILED' $O/unit_dev7.log | head -3 | tr '\n' ' ')"
mkdir -p $O/config_matrix
for layout in c112:56-111,168-223 c56:0-27,112-139; do
  name=${layout%%:*} cpus=${layout#*:}
  PYTHONPATH=$D7 taskset -c $cpus python3 $K/config_matrix.py --tree $D7 --out $O/config_matrix/dev7_$name.json \
    > $O/config_matrix/dev7_$name.log 2>&1
  log "config matrix dev7 $name rc $? $(python3 -c '
import json, sys
rows = json.load(open(sys.argv[1]))
row = rows["examples/configs/qwen3_omni_colocated_h200.yaml"]
errors = sum(1 for value in rows.values() if "error" in value)
print("colocated default: cpus", row.get("stage_cpus"), "intraop", row.get("intraop_threads"), "copies request",
      row.get("request_processor_copies"), "lane", row.get("video_lane_processor_copies"), "| rows", len(rows), "errors", errors)' $O/config_matrix/dev7_$name.json 2>&1 | tail -1)"
done
cd $O
identity() {
  local tree=$1 cpus=$2 threads=$3; shift 3
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=$threads taskset -c $cpus python3 $K/preprocess_shared_identity.py "$@")
}
identity $D7 56-111,168-223 112 --threads 8 --image $O/id.png --out $O/id_dev7.json --against $O/id_main.json \
  > $O/id_dev7.log 2>&1
log "identity dev7 112 cpus rc $? $(grep -E 'differ' $O/id_dev7.log | sed 's/.*: //' | tr '\n' ' ')"
identity $D7 56-63,168-175 8 --threads 8 --image $O/id.png --out $O/id_dev7_16.json --against $O/id_main.json \
  > $O/id_dev7_16.log 2>&1
log "identity dev7 16 cpus rc $? $(grep -E 'differ' $O/id_dev7_16.log | sed 's/.*: //' | tr '\n' ' ')"
log "cards before m1 $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"
python3 $K/verify_pair.py --out $O/m1 --arm main=$M --arm dev=$D7 --preset colocated \
  --cells warm,speech_c16,speech_open_beside_video,speech_closed_beside_videos,videomme_c16,videomme_talker_c16,videoamme_c16,mmsu_c64,mmmu_c64,image_beside_videos,audio_beside_videos,mixed,failures
log "m1 done $(grep -c ' worse |' $O/m1/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/m4 --arm main=$M --arm dev=$D7 --preset colocated \
  --cpus-card0 0-27,112-139 --cpus-card1 28-55,140-167 \
  --cells warm,speech_c16,speech_open_beside_video,speech_closed_beside_videos,videomme_c16,videomme_talker_c16,mmsu_c64,mixed
log "m4 done $(grep -c ' worse |' $O/m4/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/m2 --arm main=$M --arm dev=$D7 --preset colocated_h20 \
  --cells warm,speech_closed_beside_videos,speech_open_beside_video,videomme_c16,videoamme_c16,image_beside_videos,mixed,failures
log "m2 done $(grep -c ' worse |' $O/m2/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/m3 --arm main=$M --arm dev=$D7 --preset colocated \
  --extra "main=--preprocessing.factory.max_concurrency 4" --extra "dev=--preprocessing.factory.max_concurrency 4" \
  --cells warm,mmsu_c64,mmmu_c64,speech_c16,audio_beside_videos,speech_closed_beside_videos,videomme_c16
log "m3 done $(grep -c ' worse |' $O/m3/report.txt) rows worse in every block"
(cd $D7 && PYTHONPATH=$D7 timeout 3000 python3 -m pytest -q -p no:cacheprovider -s \
  tests/test_model/test_qwen3_omni_realtime.py > $O/realtime_dev7.log 2>&1)
log "realtime dev7 rc $? $(grep -E '[0-9]+ (passed|failed)' $O/realtime_dev7.log | tail -1)"
log "q1129_y done"
