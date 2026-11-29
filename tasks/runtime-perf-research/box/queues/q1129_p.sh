#!/usr/bin/env bash
# 11-29 lease, node-0001, after q1129_n and q1129_o: dev4 717505ddc (dev3 with the video lane's frame threads holding
# OpenMP teams sized from the CPUs the stage's other teams leave, and its request and media threads on one torch thread).
# q1129_o: after 16 videos on the lane, dev3's serial thread's 7 OpenMP workers slept 173 times an audio request against
# 2 on main (176.6 against 189.3 requests a second), because the lane's teams brought the process to 120 OpenMP threads
# for 112 CPUs and libgomp cut every worker's spin to 100 rounds; with no video sent dev3 matched main.
#   n3    main against dev4 at limit 8, MMSU c64 alone on the colocated H200 config, same-time pairs swapped
#   then, no server up, at once on separate sockets:
#   rate7 card 1's socket: main, dev3 and dev4 at limit 8, each after 16 videos, two rounds: the audio drain with the
#         serial team's sleeps, and the 16 videos' rate (the video lane's speed at the new team sizes)
#   unit  card 0's socket: the suites the diff reaches and the config matrix, on dev4
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D3=/workspace/dev3 D4=/workspace/dev4
CPUS=56-111,168-223
UNIT_CPUS=0-55,112-167
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
until grep -q "q1129_n done" $O/queue.log && grep -q "q1129_o done" $O/queue.log; do sleep 15; done
log "q1129_p start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
cd /workspace/sglang-omni
git fetch -q origin dev/qwen3-omni-preprocessing-request-threads
git worktree add -q --detach $D4 717505ddc49dcfd844237eaead498eec950fe9f7
log "kit $(git -C /workspace/kit log --oneline -1) dev4 $(git -C $D4 rev-parse --short HEAD) $(git -C $D4 rev-parse --short=12 HEAD:sglang_omni)"
cd $O
python3 $K/verify_pair.py --out $O/n3 --arm main=$M --arm omp=$D4 --preset colocated --cells warm,mmsu_c64
log "n3 done $(grep 'mmsu: QPS' $O/n3/report.txt | tr -s ' ')"
unit() {
  cd $D4
  PYTHONPATH=$D4 taskset -c $UNIT_CPUS python3 -m pytest -q -p no:cacheprovider tests/unit_test/qwen3_omni \
    tests/unit_test/preprocessing tests/unit_test/minicpm_o tests/unit_test/config > $O/unit_dev4.log 2>&1
  log "unit dev4 rc $? $(grep -E '[0-9]+ (passed|failed)' $O/unit_dev4.log | tail -1) $(grep -E '^FAILED' $O/unit_dev4.log | head -3 | tr '\n' ' ')"
  PYTHONPATH=$D4 taskset -c $UNIT_CPUS python3 $K/config_matrix.py --tree $D4 --out $O/config_matrix/dev4.json \
    > $O/config_matrix/dev4.log 2>&1
  log "config matrix dev4 rc $?"
}
rate() {
  local name=$1 tree=$2; shift 2
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=8 taskset -c $CPUS python3 $K/serial_stage_rate.py \
    --out $O/rate7/$name.json --freeze --time-calls --thread-stats --warm-videos 16 "$@") > $O/rate7/$name.log 2>&1
  log "rate7 $name rc $? $(python3 -c '
import json, sys
record = json.load(open(sys.argv[1]))
audio = record["modalities"]["audio"]
serial = audio["threads"].get("native:stage-serial", {"threads": 0, "voluntary": 0})
native = sum(group["threads"] for name, group in audio["threads"].items() if name.startswith("native:"))
print(round(audio["requests_per_second"], 1), "processor", audio["processor_ms_per_request"], "serial omp",
      serial["threads"], "sleeps a request", round(serial["voluntary"] / audio["requests"], 1), "native threads", native,
      "videos a second", round(record["warm_videos"]["requests_per_second"], 2))' $O/rate7/$name.json)"
}
rates() {
  mkdir -p $O/rate7
  for round in 1 2; do
    rate main_$round $M
    rate dev3_$round $D3 --limit 8
    rate dev4_$round $D4 --limit 8
  done
}
unit &
rates
wait
log "q1129_p done"
