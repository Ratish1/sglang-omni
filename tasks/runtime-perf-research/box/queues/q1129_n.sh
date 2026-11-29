#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_l: dev3 95ae8f0be (dev2 with the video lane's frame threads copying the HF processor
# from a pool of their own, so the thread running requests without video keeps the shared processor as main's stage does).
# q1129_j measured dev at limit 8 serving MMSU c64 2.3 % below dev at limit 0 in both blocks, and under limit 8 that thread
# took the first copy from the pool it shared with the frame threads. The dev3 worktree is already in place.
#   n1    dev2 at limit 0 against dev3 at limit 8, MMSU c64 alone on the colocated H200 config, same-time pairs swapped
#   n2    main against dev3 at limit 8, the same cells
#   then, no server up, at once on separate sockets:
#   rate5 the serial drain on card 1's socket CPUs, heap frozen before the read pass as a served stage's is, each call
#         timed: main, dev2 at limit 8, dev3 at limit 8, three interleaved rounds
#   unit  the suites the diff reaches and the config matrix, on dev3, on card 0's socket CPUs
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D2=/workspace/dev2 D3=/workspace/dev3
CPUS=56-111,168-223
UNIT_CPUS=0-55,112-167
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
log "q1129_n start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
log "kit $(git -C /workspace/kit log --oneline -1) dev3 $(git -C $D3 rev-parse --short HEAD) $(git -C $D3 rev-parse --short=12 HEAD:sglang_omni)"
cd $O
LIMIT="--preprocessing.factory.max_running_video_requests"
python3 $K/verify_pair.py --out $O/n1 --arm zero=$D2 --arm fix=$D3 --extra "zero=$LIMIT 0" --preset colocated \
  --cells warm,mmsu_c64
log "n1 done $(grep 'mmsu: QPS' $O/n1/report.txt | tr -s ' ')"
python3 $K/verify_pair.py --out $O/n2 --arm main=$M --arm fix=$D3 --preset colocated --cells warm,mmsu_c64
log "n2 done $(grep 'mmsu: QPS' $O/n2/report.txt | tr -s ' ')"
unit() {
  cd $D3
  PYTHONPATH=$D3 taskset -c $UNIT_CPUS python3 -m pytest -q -p no:cacheprovider tests/unit_test/qwen3_omni \
    tests/unit_test/config > $O/unit_dev3.log 2>&1
  log "unit dev3 rc $? $(grep -E '[0-9]+ (passed|failed)' $O/unit_dev3.log | tail -1) imports $(PYTHONPATH=$D3 python3 -c 'import sglang_omni; print(sglang_omni.__file__)')"
  PYTHONPATH=$D3 taskset -c $UNIT_CPUS python3 $K/config_matrix.py --tree $D3 --out $O/config_matrix/dev3.json \
    > $O/config_matrix/dev3.log 2>&1
  log "config matrix dev3 rc $?"
}
rate() {
  local name=$1 tree=$2; shift 2
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=8 taskset -c $CPUS python3 $K/serial_stage_rate.py \
    --out $O/rate5/$name.json --freeze --time-calls "$@") > $O/rate5/$name.log 2>&1
  log "rate5 $name rc $? $(grep -E '^\{' $O/rate5/$name.log | python3 -c 'import json,sys; d=json.loads(sys.stdin.read())["audio"]; print(round(d["requests_per_second"],1), "gc", d["gc_ms"], "process", d["process_ms_per_request"], "processor", d["processor_ms_per_request"], "audio load", d["audio_load_ms_per_request"])')"
}
rates() {
  mkdir -p $O/rate5
  for round in 1 2 3; do
    rate main_$round $M
    rate lane_$round $D2 --limit 8
    rate fix_$round $D3 --limit 8
  done
}
unit &
rates
wait
log "q1129_n done"
