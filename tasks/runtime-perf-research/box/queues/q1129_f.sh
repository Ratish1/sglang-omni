#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_e, no server up: preprocessing byte identity on the landing base (main 3718a9855's
# serial stage against dev2 18b31e7c0 with 8 video threads, on 112 and on 16 CPUs, preprocess_shared_identity.py), then
# the realtime model tests on main and on dev2, one at a time on card 0 (each launches its own default pipeline with
# --enable-realtime, which reaches the PR's preprocessing stage).
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D2=/workspace/dev2
CPUS=56-111,168-223
SMALL=56-63,168-175
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
run() {
  local tree=$1 cpus=$2 threads=$3; shift 3
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=$threads taskset -c $cpus python3 "$@")
}
until grep -q "q1129_e done" $O/queue.log; do sleep 30; done
log "q1129_f start"
python3 -c "import numpy as np; from PIL import Image; Image.fromarray(np.random.default_rng(0).integers(0, 255, (480, 640, 3)).astype('uint8')).save('$O/id.png')"
run $M $CPUS 112 $K/preprocess_shared_identity.py --threads 1 --image $O/id.png --out $O/id_main.json > $O/id_main.log 2>&1
log "identity main rc $? $(grep -E '^serial' $O/id_main.log | head -1)"
run $D2 $CPUS 112 $K/preprocess_shared_identity.py --threads 8 --image $O/id.png --out $O/id_dev2.json \
  --against $O/id_main.json > $O/id_dev2.log 2>&1
log "identity dev2 112 cpus rc $? $(grep -E 'differ' $O/id_dev2.log | sed 's/.*: //' | tr '\n' ' ')"
run $D2 $SMALL 8 $K/preprocess_shared_identity.py --threads 8 --image $O/id.png --out $O/id_dev2_16.json \
  --against $O/id_main.json > $O/id_dev2_16.log 2>&1
log "identity dev2 16 cpus rc $? $(grep -E 'differ' $O/id_dev2_16.log | sed 's/.*: //' | tr '\n' ' ')"
for tree in main dev2; do
  (cd /workspace/$tree && PYTHONPATH=/workspace/$tree timeout 3000 python3 -m pytest -q -p no:cacheprovider -s \
    tests/test_model/test_qwen3_omni_realtime.py > $O/realtime_$tree.log 2>&1)
  log "realtime $tree rc $? $(tail -1 $O/realtime_$tree.log)"
done
log "q1129_f done"
