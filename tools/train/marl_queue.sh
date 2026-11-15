#!/usr/bin/env bash
# The MARL comparison against the PPO transformer control (arch_tf, arch_tf_s2): each variant trains the
# control's protocol, 4 hours from scratch then 4 hours warm-started at --lr 1e-4, annealed each time.
#   GPU=1 WAIT_PID=<pid> tools/train/marl_queue.sh mmd coma
# Variants: mmd (--algo mmd), coma, mappo (--arch), nfsp (--nfsp-eta 0.3). WAIT_PID: start when it exits.
set -u
cd "$(dirname "$0")/../.."
GPU=${GPU:-3}
MINUTES=${MINUTES:-240}
declare -A FLAGS=([mmd]="--algo mmd" [coma]="--arch coma" [mappo]="--arch mappo" [nfsp]="--nfsp-eta 0.3")
declare -A KEEP=([mmd]="--algo mmd" [coma]="" [mappo]="" [nfsp]="--nfsp-eta 0.3")  # what a warm start repeats
if [ -n "${WAIT_PID:-}" ]; then while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done; fi
mkdir -p artifacts/arch_logs
for v in "$@"; do
  for stage in 1 2; do
    tag=marl_$v; [ $stage -eq 2 ] && tag=marl_${v}_s2
    out=artifacts/ppo_${tag}.npz
    if [ -f "$out" ]; then echo "skip $tag"; continue; fi
    if [ $stage -eq 1 ]; then start="${FLAGS[$v]}"; else start="--init marl_$v --lr 1e-4 ${KEEP[$v]}"; fi
    echo "$(date -Is) start $tag"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$GPU uv run --group rl python tools/train/train_league.py $start \
      --minutes "$MINUTES" --anneal --device cuda:0 --save "$out" > "artifacts/arch_logs/${tag}.log" 2>&1
    echo "$(date -Is) end $tag: exit $?"
  done
done
