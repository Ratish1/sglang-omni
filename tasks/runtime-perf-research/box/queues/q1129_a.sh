#!/usr/bin/env bash
# 11-29 lease, node-0001: the speech underrun owner on H20 bytes, on the PR's landing base. Speech c16 closed loop beside
# 8 looping Video-MME videos, both cards held to an H20's free memory, hop probe with talker batches, row waits,
# retractions and thinker steps. Block 1 main 3718a9855 on card 0 against dev 9d45b85a8 (the PR merged on that main) on
# card 1, block 2 swapped, block 3 dev with one running video against dev with main's serial stage (limit 0), which
# splits videos preprocessed at once from requests without video no longer waiting behind one.
set -u
O=/data/v1129
K=/workspace/kit/tasks/runtime-perf-research/box
M=/workspace/main D=/workspace/dev
H20_FREE_MIB=97871
export SGLANG_OMNI_STARTUP_TIMEOUT=3600
export OMNI_ARRIVAL_SEED=3451
export OMNI_HOP_PROBE_TALKER_BATCHES=1
export OMNI_HOP_PROBE_THINKER_STEPS=1
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
note() { log "boot $1 $(git -C $2 rev-parse --short HEAD) $(git -C $2 rev-parse --short=12 HEAD:sglang_omni) $3 start"; }
cpus_of() { if [ $1 = 1 ]; then echo 56-111,168-223; else echo 0-55,112-167; fi; }
port_of() { echo $((20000 + 4000 * $1 + $2)); }
both() {
  eval "$1" &
  local a=$!
  eval "$2" &
  local b=$!
  wait $a $b
}
video_loop() {
  local name=$1 tree=$2 driver=$3 port=$4 cpus=$5
  cd $tree
  pass=0
  while kill -0 $driver 2>/dev/null; do
    PYTHONPATH=$tree taskset -c $cpus python3 $K/videomme_speed.py --host 127.0.0.1 --port $port \
      --repo-id zhaochenyang20/Video_MME_ci --video-fps 2 --video-max-frames 128 --video-max-pixels 401408 \
      --max-tokens 256 --timeout-s 500 --warmup 0 --max-concurrency 8 \
      --output-dir $O/$name/video_pass$pass --disable-tqdm >> $O/$name.video.log 2>&1 &
    client=$!
    while kill -0 $client 2>/dev/null && kill -0 $driver 2>/dev/null; do sleep 2; done
    kill $client 2>/dev/null
    wait $client 2>/dev/null
    pass=$((pass + 1))
  done
}
traced() {
  local name=$1 tree=$2 card=$3 offset=$4 extra=${5:-}
  local cpus=$(cpus_of $card) port=$(port_of $card $offset)
  mkdir -p $O/$name
  python3 $K/ballast.py --card $card --free-mib $H20_FREE_MIB --ready-file $O/$name/ballast.txt > $O/$name/ballast.log 2>&1 &
  local ballast=$!
  until [ -s $O/$name/ballast.txt ] || ! kill -0 $ballast 2>/dev/null; do sleep 2; done
  note $name $tree "H20 bytes on card $card, traced, speech c16 closed loop beside 8 looping videos, extra '$extra'"
  taskset -c $cpus python3 $K/baseline.py --tree $tree --model omni_colocated_h20_on_h200 --card $card --port $port \
    --out $O/$name --loads 16 --omni-chunk-audio --probe --passes warm,events --serve-extra "$extra" \
    > $O/$name.driver.log 2>&1 &
  local driver=$!
  until curl -sf --max-time 2 http://127.0.0.1:$port/health > /dev/null || ! kill -0 $driver 2>/dev/null; do sleep 5; done
  video_loop $name $tree $driver $port $cpus &
  local looper=$!
  wait $driver
  local rc=$?
  wait $looper
  kill $ballast 2>/dev/null
  wait $ballast 2>/dev/null
  log "boot $name rc $rc row waits $(cat $O/$name/probe/*.jsonl 2>/dev/null | grep -c '\"k\": \"te\"') queued $(cat $O/$name/probe/*.jsonl 2>/dev/null | grep -c '\"k\": \"aq\"') retractions $(grep -c 'Retract requests' $O/$name/serve.log)"
}
read_block() {
  python3 $K/playback_margin.py "$@" >> $O/queue.log 2>&1
  (cd $K && python3 long_gaps.py --cell c16_events --min-ms 600 "$@") >> $O/long_gaps.txt 2>&1
  (cd $K && python3 chunk_gap_parts.py --cell c16_events "$@") >> $O/gap_parts.txt 2>&1
}
log "q1129_a start"
both "traced a1_main $M 0 2200" "traced a1_dev $D 1 2200"
read_block $O/a1_main $O/a1_dev
both "traced a2_dev $D 0 2400" "traced a2_main $M 1 2400"
read_block $O/a2_dev $O/a2_main
both "traced a3_dev_one $D 0 2600 '--preprocessing.factory.max_running_video_requests 1'" \
  "traced a3_dev_zero $D 1 2600 '--preprocessing.factory.max_running_video_requests 0'"
read_block $O/a3_dev_one $O/a3_dev_zero
log "q1129_a done"
