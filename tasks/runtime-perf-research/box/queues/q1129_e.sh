#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_g: the thinker speech cadence fix on its own and on the PR.
#   cadence  dev/qwen3-omni-thinker-speech-cadence 5a813a0cd (main 3718a9855 plus thinker prefill deferred, after a
#            step longer than an 80 ms codec frame while a row feeding the talker decodes, for the decode rounds
#            that bring it back to a token a frame, sized from the measured step and decode round)
#   stack    dev/qwen3-omni-preprocessing-with-speech-cadence d2225b9f8 (dev2 18b31e7c0 with cadence merged)
# Unit suites the fix reaches on cadence and on stack, then same-time pairs swapped: main against cadence (the fix
# PR's A/B) and main against stack (the end state against today), each on H20 bytes and on the colocated config.
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main C=/workspace/cadence S=/workspace/stack
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_g done" $O/queue.log; do sleep 30; done
log "q1129_e start"
for tree in cadence stack; do
  cd /workspace/$tree
  PYTHONPATH=/workspace/$tree python3 -m pytest -q -p no:cacheprovider tests/unit_test/scheduling \
    tests/unit_test/qwen3_omni tests/unit_test/preprocessing tests/unit_test/pipeline/test_runtime_schema.py \
    > $O/unit_$tree.log 2>&1
  log "unit $tree rc $? $(tail -1 $O/unit_$tree.log)"
done
H20_CELLS=warm,speech_closed_beside_videos,speech_open_beside_video,mixed,videomme_c16,image_beside_videos
COLOCATED_CELLS=warm,speech_c16,speech_c64,speech_open_beside_video,speech_closed_beside_videos,videomme_c16,videomme_talker_c16,mixed
python3 $K/verify_pair.py --out $O/e1 --arm main=$M --arm cadence=$C --preset colocated_h20 --cells $H20_CELLS
log "e1 done $(grep -c ' worse |' $O/e1/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/e2 --arm main=$M --arm cadence=$C --preset colocated --cells $COLOCATED_CELLS
log "e2 done $(grep -c ' worse |' $O/e2/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/e3 --arm main=$M --arm stack=$S --preset colocated_h20 --cells $H20_CELLS
log "e3 done $(grep -c ' worse |' $O/e3/report.txt) rows worse in every block"
python3 $K/verify_pair.py --out $O/e4 --arm main=$M --arm stack=$S --preset colocated --cells $COLOCATED_CELLS
log "e4 done $(grep -c ' worse |' $O/e4/report.txt) rows worse in every block"
log "q1129_e done"
