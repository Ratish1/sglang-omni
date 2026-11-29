#!/usr/bin/env bash
# 11-29 lease, node-0001, 2 H200s, 10 h: #3452 on its landing base across every Qwen3-Omni path its code reaches.
# Trees: upstream main 3718a9855 and dev 9d45b85a8 (the PR head 818e48b43 with that main merged; the sglang_omni patch
# against main is the PR's patch line for line).
set -eu
O=/data/v1129
mkdir -p $O
log() { echo "$* $(date -u +%T)" >> $O/queue.log; }
log "setup start"
cd /workspace/sglang-omni
git fetch -q upstream 3718a98557968d94e4abea5e2cc7b3d7ed6cf771
git fetch -q origin dev/qwen3-omni-preprocessing-request-threads
git worktree add -q --detach /workspace/main 3718a98557968d94e4abea5e2cc7b3d7ed6cf771
git worktree add -q --detach /workspace/dev 9d45b85a8af2176c67ba49196dc7a7fb14c4855d
git fetch -q origin analysis/runtime-perf-research && git worktree add -q --detach /workspace/kit FETCH_HEAD
for tree in main dev kit; do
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
