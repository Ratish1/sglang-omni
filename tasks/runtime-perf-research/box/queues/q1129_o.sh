#!/usr/bin/env bash
# 11-29 lease, node-0001, beside q1129_n's drain rounds on card 1's socket, on card 0's socket CPUs, no server up: whether
# the served MMSU c64 gap at limit 8 (n1 -3.0 %, n2 -1.9 % with the serial thread on the shared processor) is libgomp
# throttling its spin wait. torch's OpenMP is libgomp, which spins 300,000 times before a worker sleeps unless the OpenMP
# threads it manages outnumber the process's CPUs, then 100 (GOMP_SPINCOUNT, OMP_WAIT_POLICY unset). The served warm cell
# sends videos, so the lane's frame and media threads each start a team of OMP_NUM_THREADS beside the serial thread's.
# serial_stage_rate.py with the heap frozen, each call timed and the threads' context switches counted, two interleaved
# rounds: main after 16 videos, dev3 at limit 8 after 16 videos, dev3 at limit 8 with no videos sent.
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D3=/workspace/dev3
CPUS=0-55,112-167
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
rate() {
  local name=$1 tree=$2; shift 2
  (cd $tree && PYTHONPATH=$tree OMP_NUM_THREADS=8 taskset -c $CPUS python3 $K/serial_stage_rate.py \
    --out $O/rate6/$name.json --freeze --time-calls --thread-stats "$@") > $O/rate6/$name.log 2>&1
  log "rate6 $name rc $? $(grep -E '^\{' $O/rate6/$name.log | python3 -c '
import json, sys
audio = json.loads(sys.stdin.read())["audio"]
threads = audio["threads"]
serial = threads.get("native:stage-serial", {"threads": 0, "voluntary": 0})
native = sum(group["threads"] for name, group in threads.items() if name.startswith("native:"))
print(round(audio["requests_per_second"], 1), "process", audio["process_ms_per_request"], "processor",
      audio["processor_ms_per_request"], "serial omp", serial["threads"], "sleeps a request",
      round(serial["voluntary"] / audio["requests"], 1), "native threads", native)')"
}
until grep -q "config matrix dev3" $O/queue.log; do sleep 20; done
log "q1129_o start"
(cd /workspace/kit && git fetch -q origin analysis/runtime-perf-research && git checkout -q FETCH_HEAD)
log "kit $(git -C /workspace/kit log --oneline -1) $(python3 -c 'import torch; print(" ".join(line.strip() for line in torch.__config__.parallel_info().splitlines() if "OpenMP" in line or "parallel backend" in line))') $(ls $(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')/lib | grep -E 'gomp|iomp' | tr '\n' ' ')"
mkdir -p $O/rate6
for round in 1 2; do
  rate main_videos_$round $M --warm-videos 16
  rate fix_videos_$round $D3 --limit 8 --warm-videos 16
  rate fix_novideo_$round $D3 --limit 8
done
log "q1129_o done"
