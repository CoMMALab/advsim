#!/usr/bin/env bash
# The architecture comparison: each variant MINUTES in the league, one after another on one GPU, scored against
# `long` as it goes (artifacts/ppo_arch_<name>[_s<stage>]_curve.jsonl). The last run is the control.
# Stage 1 starts from scratch; stage N > 1 warm-starts from stage N-1 at --lr 1e-4 (a warm start at 3e-4 first
# knocks a trained network down) and anneals again over its own MINUTES.
#   GPU=3 MINUTES=240 STAGE=2 tools/train/arch_queue.sh
set -u
cd "$(dirname "$0")/../.."
GPU=${GPU:-3}
MINUTES=${MINUTES:-240}
STAGE=${STAGE:-1}
name() { if [ "$2" -le 1 ]; then echo "arch_$1"; else echo "arch_$1_s$2"; fi; }
mkdir -p artifacts/arch_logs
for arch in ${ARCHS:-seq gnn opp mz moe tf}; do
  tag=$(name "$arch" "$STAGE")
  out=artifacts/ppo_${tag}.npz
  if [ -f "$out" ]; then echo "skip $arch: $out exists"; continue; fi
  start=(--arch "$arch")
  if [ "$STAGE" -gt 1 ]; then start=(--init "$(name "$arch" $((STAGE - 1)))" --lr 1e-4); fi
  echo "$(date -Is) start $tag"
  CUDA_VISIBLE_DEVICES=$GPU uv run --group rl python tools/train/train_league.py "${start[@]}" \
    --minutes "$MINUTES" --anneal --device cuda:0 --save "$out" > "artifacts/arch_logs/${tag}.log" 2>&1
  echo "$(date -Is) end $tag: exit $?"
done
