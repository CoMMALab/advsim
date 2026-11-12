#!/usr/bin/env bash
# The architecture comparison: each variant 4 hours from scratch in the league, one after another on one GPU,
# scored against `long` as it goes (artifacts/ppo_arch_<name>_curve.jsonl). The last run is the control.
#   GPU=3 MINUTES=240 tools/train/arch_queue.sh
set -u
cd "$(dirname "$0")/../.."
GPU=${GPU:-3}
MINUTES=${MINUTES:-240}
mkdir -p artifacts/arch_logs
for arch in ${ARCHS:-seq gnn opp mz moe tf}; do
  out=artifacts/ppo_arch_${arch}.npz
  if [ -f "$out" ]; then echo "skip $arch: $out exists"; continue; fi
  echo "$(date -Is) start $arch"
  CUDA_VISIBLE_DEVICES=$GPU uv run --group rl python tools/train/train_league.py --arch "$arch" \
    --minutes "$MINUTES" --anneal --device cuda:0 --save "$out" > "artifacts/arch_logs/${arch}.log" 2>&1
  echo "$(date -Is) end $arch: exit $?"
done
