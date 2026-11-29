#!/usr/bin/env bash
# 11-29 second lease, node-0001, after q1129_s: dev5 0bb7d043d (tree 49a4ce774c99) on every Qwen3-Omni path the PR
# reaches, main 3718a9855 against it. Other tenants keep most of the host's cores busy and move an arm run alone by up to
# 40 %, so the band two copies of main read at the same time comes first, for the drain and for the served cells.
#   aa    main against main: the drain on the halves of node 0 and on node 0 against node 1, then served on the
#         colocated H200 config, 112 CPUs a server, warm, MMSU c64, speech c16 and Video-MME c16
#   unit  the suites the diff reaches and the config matrix on dev5, then preprocessing byte identity against main's
#         serial stage on 112 and on 16 CPUs (CPU only, no server up)
#   m1    colocated H200 config, 112 CPUs a server (card 0 on node 0, card 1 on node 1; both cards sit on node 0, and
#         the swapped blocks give each arm both): every cell of the first lease's m1
#   m4    the cells the lane's thread budget can move, 56 CPUs a server (the halves of node 0, where both cards sit)
#   m2    the H20 colocated config's bytes, 112 CPUs a server
#   m3    max_concurrency 4 on both arms, 112 CPUs a server
#   rt    the realtime model tests on dev5, card 0
set -u
O=/data/v1129b
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D5=/workspace/dev5
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_s done" $O/queue.log; do sleep 30; done
log "q1129_t2 start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
log "kit $(git -C /workspace/kit log --oneline -1)"
rate() {
  local out=$1 cpus=$2 name=$3 tree=$4; shift 4
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=8 taskset -c $cpus python3 $K/serial_stage_rate.py \
    --out $O/$out/$name.json --freeze --time-calls --thread-stats --warm-videos 16 --lone-videos 8 "$@") \
    > $O/$out/$name.log 2>&1
  log "$out $name rc $? $(python3 -c '
import json, sys
record = json.load(open(sys.argv[1]))
audio = record["modalities"]["audio"]
serial = audio["threads"].get("native:stage-serial", {"threads": 0, "voluntary": 0, "involuntary": 0})
lone = record["lone_videos"]
print(round(audio["requests_per_second"], 1), "sleeps a request", round(serial["voluntary"] / audio["requests"], 1),
      "preempted", serial["involuntary"], "videos a second", round(record["warm_videos"]["requests_per_second"], 2),
      "lone video ms", lone["median_ms"], "image", round(record["modalities"]["image"]["requests_per_second"], 1),
      "speech", round(record["modalities"]["speech"]["requests_per_second"], 1))' $O/$out/$name.json 2>&1 | tail -1)"
}
aa_pair() {
  local out=$1 cpus_a=$2 cpus_b=$3
  mkdir -p $O/$out
  for block in 1 2; do
    rate $out $cpus_a main_b${block}_a $M &
    rate $out $cpus_b main_b${block}_b $M
    wait
  done
}
aa_pair aa_c56 0-27,112-139 28-55,140-167
aa_pair aa_c112 0-55,112-167 56-111,168-223
python3 $K/verify_pair.py --out $O/aa_served --arm main=$M --arm again=$M --preset colocated \
  --cells warm,mmsu_c64,speech_c16,videomme_c16
log "aa served done $(grep -E 'QPS|first audio mean' $O/aa_served/report.txt | tr -s ' ' | tr '\n' ';')"
cd $D5
PYTHONPATH=$D5 python3 -m pytest -q -p no:cacheprovider tests/unit_test/qwen3_omni tests/unit_test/preprocessing \
  tests/unit_test/minicpm_o tests/unit_test/ming_omni tests/unit_test/pipeline/test_runtime_schema.py \
  tests/unit_test/config > $O/unit_dev5.log 2>&1
log "unit dev5 rc $? $(grep -E '[0-9]+ (passed|failed)' $O/unit_dev5.log | tail -1) $(grep -E '^FAILED' $O/unit_dev5.log | head -3 | tr '\n' ' ')"
mkdir -p $O/config_matrix
for layout in c112:56-111,168-223 c56:0-27,112-139; do
  name=${layout%%:*} cpus=${layout#*:}
  PYTHONPATH=$D5 taskset -c $cpus python3 $K/config_matrix.py --tree $D5 --out $O/config_matrix/dev5_$name.json \
    > $O/config_matrix/dev5_$name.log 2>&1
  log "config matrix dev5 $name rc $? $(python3 -c '
import json, sys
rows = json.load(open(sys.argv[1]))
row = rows["examples/configs/qwen3_omni_colocated_h200.yaml"]
errors = sum(1 for value in rows.values() if "error" in value)
print("colocated default: cpus", row.get("stage_cpus"), "intraop", row.get("intraop_threads"), "copies request",
      row.get("request_processor_copies"), "lane", row.get("video_lane_processor_copies"), "| rows", len(rows), "errors", errors)' $O/config_matrix/dev5_$name.json 2>&1 | tail -1)"
done
cd $O
python3 -c "import numpy as np; from PIL import Image; Image.fromarray(np.random.default_rng(0).integers(0, 255, (480, 640, 3)).astype('uint8')).save('$O/id.png')"
identity() {
  local tree=$1 cpus=$2 threads=$3; shift 3
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=$threads taskset -c $cpus python3 $K/preprocess_shared_identity.py "$@")
}
identity $M 56-111,168-223 112 --threads 1 --image $O/id.png --out $O/id_main.json > $O/id_main.log 2>&1
log "identity main rc $? $(grep -E '^serial' $O/id_main.log | head -1)"
identity $D5 56-111,168-223 112 --threads 8 --image $O/id.png --out $O/id_dev5.json --against $O/id_main.json \
  > $O/id_dev5.log 2>&1
log "identity dev5 112 cpus rc $? $(grep -E 'differ' $O/id_dev5.log | sed 's/.*: //' | tr '\n' ' ')"
identity $D5 56-63,168-175 8 --threads 8 --image $O/id.png --out $O/id_dev5_16.json --against $O/id_main.json \
  > $O/id_dev5_16.log 2>&1
log "identity dev5 16 cpus rc $? $(grep -E 'differ' $O/id_dev5_16.log | sed 's/.*: //' | tr '\n' ' ')"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ' | sed 's/^/cards before m1 /' >> $O/queue.log; echo >> $O/queue.log
python3 $K/verify_pair.py --out $O/m1 --arm main=$M --arm dev=$D5 --preset colocated \
  --cells warm,speech_c16,speech_open_beside_video,speech_closed_beside_videos,videomme_c16,videomme_talker_c16,videoamme_c16,mmsu_c64,mmmu_c64,image_beside_videos,audio_beside_videos,mixed,failures
log "m1 done $(grep -c ' worse |' $O/m1/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/m4 --arm main=$M --arm dev=$D5 --preset colocated \
  --cpus-card0 0-27,112-139 --cpus-card1 28-55,140-167 \
  --cells warm,speech_c16,speech_open_beside_video,speech_closed_beside_videos,videomme_c16,videomme_talker_c16,mmsu_c64,mixed
log "m4 done $(grep -c ' worse |' $O/m4/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/m2 --arm main=$M --arm dev=$D5 --preset colocated_h20 \
  --cells warm,speech_closed_beside_videos,speech_open_beside_video,videomme_c16,videoamme_c16,image_beside_videos,mixed,failures
log "m2 done $(grep -c ' worse |' $O/m2/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/m3 --arm main=$M --arm dev=$D5 --preset colocated \
  --extra "main=--preprocessing.factory.max_concurrency 4" --extra "dev=--preprocessing.factory.max_concurrency 4" \
  --cells warm,mmsu_c64,mmmu_c64,speech_c16,audio_beside_videos,speech_closed_beside_videos,videomme_c16
log "m3 done $(grep -c ' worse |' $O/m3/report.txt) rows worse in every block"
(cd $D5 && PYTHONPATH=$D5 timeout 3000 python3 -m pytest -q -p no:cacheprovider -s \
  tests/test_model/test_qwen3_omni_realtime.py > $O/realtime_dev5.log 2>&1)
log "realtime dev5 rc $? $(grep -E '[0-9]+ (passed|failed)' $O/realtime_dev5.log | tail -1)"
log "q1129_t2 done"
