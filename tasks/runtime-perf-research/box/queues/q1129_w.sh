#!/usr/bin/env bash
# 11-29 second lease, node-0001, after q1129_v: dev6 96a413253 (tree 45af785887f9), dev5 with the media threads taking
# teams from the CPUs the frame threads leave (7 at 112 CPUs, 1 at 56, where dev6 is dev5). q1129_u P3: media teams of
# 7 ran 16 concurrent videos 9 / 16 % faster than dev5 at 112 CPUs, with the serial path no worse; P1 and P2: the lane's
# idle teams and a frame team at the CPU count cost the serial path nothing.
#   unit   dev6's suites, the config matrix at 112 and 56 CPUs, preprocessing byte identity against main on 112 and 16
#   lane   dev3 (the PR head's lane) against dev6 at 112 CPUs, node 0 against node 1, phases aligned, swapped
#   m1     colocated H200 config, 112 CPUs a server: every cell of the first lease's m1
#   m4     the cells the lane's thread budget can move, 56 CPUs a server (the halves of node 0, where both cards sit)
#   m2     the H20 colocated config's bytes, 112 CPUs a server
#   m3     max_concurrency 4 on both arms, 112 CPUs a server
#   rt     the realtime model tests on dev6
# The main against main band of this lease (aa): served MMSU c64 and Video-MME c16 move 11 and 7 % between same-time
# copies of main under the other tenants' load, the GPU-bound speech cells under 1 %.
set -u
O=/data/v1129b
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D3=/workspace/dev3 D6=/workspace/dev6
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_v done" $O/queue.log; do sleep 15; done
log "q1129_w start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
cd /workspace/sglang-omni
git fetch -q origin dev/qwen3-omni-preprocessing-request-threads
git worktree add -q --detach $D6 96a41325379e1e4c369065dea15de19111fdc418
log "kit $(git -C /workspace/kit log --oneline -1) dev6 $(git -C $D6 rev-parse --short HEAD) $(git -C $D6 rev-parse --short=12 HEAD:sglang_omni)"
cd $D6
PYTHONPATH=$D6 python3 -m pytest -q -p no:cacheprovider tests/unit_test/qwen3_omni tests/unit_test/preprocessing \
  tests/unit_test/minicpm_o tests/unit_test/ming_omni tests/unit_test/pipeline/test_runtime_schema.py \
  tests/unit_test/config > $O/unit_dev6.log 2>&1
log "unit dev6 rc $? $(grep -E '[0-9]+ (passed|failed)' $O/unit_dev6.log | tail -1) $(grep -E '^FAILED' $O/unit_dev6.log | head -3 | tr '\n' ' ')"
mkdir -p $O/config_matrix
for layout in c112:56-111,168-223 c56:0-27,112-139; do
  name=${layout%%:*} cpus=${layout#*:}
  PYTHONPATH=$D6 taskset -c $cpus python3 $K/config_matrix.py --tree $D6 --out $O/config_matrix/dev6_$name.json \
    > $O/config_matrix/dev6_$name.log 2>&1
  log "config matrix dev6 $name rc $? $(python3 -c '
import json, sys
rows = json.load(open(sys.argv[1]))
row = rows["examples/configs/qwen3_omni_colocated_h200.yaml"]
errors = sum(1 for value in rows.values() if "error" in value)
print("colocated default: cpus", row.get("stage_cpus"), "intraop", row.get("intraop_threads"), "copies request",
      row.get("request_processor_copies"), "lane", row.get("video_lane_processor_copies"), "| rows", len(rows), "errors", errors)' $O/config_matrix/dev6_$name.json 2>&1 | tail -1)"
done
cd $O
python3 -c "import numpy as np; from PIL import Image; Image.fromarray(np.random.default_rng(0).integers(0, 255, (480, 640, 3)).astype('uint8')).save('$O/id.png')"
identity() {
  local tree=$1 cpus=$2 threads=$3; shift 3
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=$threads taskset -c $cpus python3 $K/preprocess_shared_identity.py "$@")
}
identity $M 56-111,168-223 112 --threads 1 --image $O/id.png --out $O/id_main.json > $O/id_main.log 2>&1
log "identity main rc $? $(grep -E '^serial' $O/id_main.log | head -1)"
identity $D6 56-111,168-223 112 --threads 8 --image $O/id.png --out $O/id_dev6.json --against $O/id_main.json \
  > $O/id_dev6.log 2>&1
log "identity dev6 112 cpus rc $? $(grep -E 'differ' $O/id_dev6.log | sed 's/.*: //' | tr '\n' ' ')"
identity $D6 56-63,168-175 8 --threads 8 --image $O/id.png --out $O/id_dev6_16.json --against $O/id_main.json \
  > $O/id_dev6_16.log 2>&1
log "identity dev6 16 cpus rc $? $(grep -E 'differ' $O/id_dev6_16.log | sed 's/.*: //' | tr '\n' ' ')"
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
print(round(audio["requests_per_second"], 1), "sleeps a request", round(serial["voluntary"] / audio["requests"], 1),
      "videos a second", round(record["warm_videos"]["requests_per_second"], 2), "lone video ms",
      record["lone_videos"]["median_ms"], "image", round(record["modalities"]["image"]["requests_per_second"], 1),
      "speech", round(record["modalities"]["speech"]["requests_per_second"], 1))' $O/$out/$name.json 2>&1 | tail -1)"
}
out=w_c112_dev3_dev6
mkdir -p $O/$out
for block in 1 2; do
  if [ $block = 1 ]; then a_arm=dev3 a_tree=$D3 b_arm=dev6 b_tree=$D6; else a_arm=dev6 a_tree=$D6 b_arm=dev3 b_tree=$D3; fi
  rate $out 0-55,112-167 ${a_arm}_b${block}_a $O/$out/align_b$block $a_tree --limit 8 &
  rate $out 56-111,168-223 ${b_arm}_b${block}_b $O/$out/align_b$block $b_tree --limit 8
  wait
done
log "cards before m1 $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"
python3 $K/verify_pair.py --out $O/m1 --arm main=$M --arm dev=$D6 --preset colocated \
  --cells warm,speech_c16,speech_open_beside_video,speech_closed_beside_videos,videomme_c16,videomme_talker_c16,videoamme_c16,mmsu_c64,mmmu_c64,image_beside_videos,audio_beside_videos,mixed,failures
log "m1 done $(grep -c ' worse |' $O/m1/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/m4 --arm main=$M --arm dev=$D6 --preset colocated \
  --cpus-card0 0-27,112-139 --cpus-card1 28-55,140-167 \
  --cells warm,speech_c16,speech_open_beside_video,speech_closed_beside_videos,videomme_c16,videomme_talker_c16,mmsu_c64,mixed
log "m4 done $(grep -c ' worse |' $O/m4/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/m2 --arm main=$M --arm dev=$D6 --preset colocated_h20 \
  --cells warm,speech_closed_beside_videos,speech_open_beside_video,videomme_c16,videoamme_c16,image_beside_videos,mixed,failures
log "m2 done $(grep -c ' worse |' $O/m2/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/m3 --arm main=$M --arm dev=$D6 --preset colocated \
  --extra "main=--preprocessing.factory.max_concurrency 4" --extra "dev=--preprocessing.factory.max_concurrency 4" \
  --cells warm,mmsu_c64,mmmu_c64,speech_c16,audio_beside_videos,speech_closed_beside_videos,videomme_c16
log "m3 done $(grep -c ' worse |' $O/m3/report.txt) rows worse in every block"
(cd $D6 && PYTHONPATH=$D6 timeout 3000 python3 -m pytest -q -p no:cacheprovider -s \
  tests/test_model/test_qwen3_omni_realtime.py > $O/realtime_dev6.log 2>&1)
log "realtime dev6 rc $? $(grep -E '[0-9]+ (passed|failed)' $O/realtime_dev6.log | tail -1)"
log "q1129_w done"
