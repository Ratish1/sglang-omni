#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_c: the verification loop over every Qwen3-Omni path #3452's code reaches, main
# 3718a9855 against dev 9d45b85a8 (the PR merged on that main), same-time pairs on the two cards, swapped.
#   unit  the suites the diff reaches, on dev, no server up
#   m1    colocated H200 config: speech alone, speech beside video open and closed loop, video text and speech output,
#         video with sound, audio and image alone and beside looping videos, everything at once, the failure paths
#   m2    the H20 colocated config's bytes, the cells where memory and the shared card bind
#   m3    the opt-in max_concurrency 4 on both arms (main's threaded stage against the PR's request threads)
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D=/workspace/dev
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_c done" $O/queue.log; do sleep 30; done
log "q1129_b start"
cd $D
PYTHONPATH=$D python3 -m pytest -q -p no:cacheprovider tests/unit_test/qwen3_omni tests/unit_test/preprocessing \
  tests/unit_test/minicpm_o tests/unit_test/ming_omni > $O/unit_dev.log 2>&1
log "unit dev rc $? $(tail -1 $O/unit_dev.log) imports $(PYTHONPATH=$D python3 -c 'import sglang_omni; print(sglang_omni.__file__)')"
python3 $K/verify_pair.py --out $O/m1 --arm main=$M --arm dev=$D --preset colocated \
  --cells warm,speech_c16,speech_open_beside_video,speech_closed_beside_videos,videomme_c16,videomme_talker_c16,videoamme_c16,mmsu_c64,mmmu_c64,image_beside_videos,audio_beside_videos,mixed,failures
log "m1 done $(grep -c ' worse |' $O/m1/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/m2 --arm main=$M --arm dev=$D --preset colocated_h20 \
  --cells warm,speech_closed_beside_videos,speech_open_beside_video,videomme_c16,videoamme_c16,image_beside_videos,mixed,failures
log "m2 done $(grep -c ' worse |' $O/m2/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/m3 --arm main=$M --arm dev=$D --preset colocated \
  --extra "main=--preprocessing.factory.max_concurrency 4" --extra "dev=--preprocessing.factory.max_concurrency 4" \
  --cells warm,mmsu_c64,mmmu_c64,speech_c16,audio_beside_videos,speech_closed_beside_videos,videomme_c16
log "m3 done $(grep -c ' worse |' $O/m3/report.txt) rows worse in every block"
log "q1129_b done"
