#!/usr/bin/env bash
# 11-29 second lease, node-0001, GPUs 0 and 1 (assigned 17:53 UTC, home empty): main 3718a9855 and dev4 8650951d9 (the
# dev branch with the OpenMP bound and the cookbook line, tree 39c06af67704), the kit, the model and the datasets.
set -eu
O=/data/v1129b
mkdir -p $O
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
log "setup start"
for pci in $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader); do
  bus=$(echo "$pci" | cut -c5- | tr 'A-F' 'a-f')
  log "card $pci numa $(cat /sys/bus/pci/devices/$bus/numa_node 2>/dev/null || echo unknown)"
done
log "numa $(lscpu | grep -E '^NUMA node[0-9] CPU' | tr -s ' ' | tr '\n' ';' || true)"
cd /workspace/sglang-omni
git fetch -q upstream 3718a98557968d94e4abea5e2cc7b3d7ed6cf771
git fetch -q origin dev/qwen3-omni-preprocessing-request-threads
git worktree add -q --detach /workspace/main 3718a98557968d94e4abea5e2cc7b3d7ed6cf771
git worktree add -q --detach /workspace/dev4 8650951d9
git fetch -q origin analysis/runtime-perf-research && git worktree add -q --detach /workspace/kit FETCH_HEAD
for tree in main dev4 kit; do
  log "tree $tree $(git -C /workspace/$tree rev-parse --short HEAD) $(git -C /workspace/$tree rev-parse --short=12 HEAD:sglang_omni 2>/dev/null)"
done
cd /workspace/main
uv pip install -q --python "$(command -v python3)" --prerelease=allow -e .
cubins=$(uv pip list --python "$(command -v python3)" 2>/dev/null | awk '/^flashinfer-(cubin|jit-cache)/ {print $1}')
if [ -n "$cubins" ]; then uv pip uninstall -q --python "$(command -v python3)" $cubins; else :; fi
log "installed $(uv pip list --python "$(command -v python3)" 2>/dev/null | grep -E '^(sglang|flashinfer|torch|torchcodec|transformers) ' | tr -s ' ' | tr '\n' ';')"
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-Omni-30B-A3B-Instruct')
snapshot_download('zhaochenyang20/seed-tts-eval-arrow', repo_type='dataset')
snapshot_download('zhaochenyang20/Video_MME_ci', repo_type='dataset')
snapshot_download('zhaochenyang20/Video_AMME_ci', repo_type='dataset')
"
log "setup done"
