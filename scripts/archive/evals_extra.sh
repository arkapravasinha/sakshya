#!/usr/bin/env bash
# Unseen-set generalisation for race, and forgetting check for the td-fine-tuned models.
set -u
cd "$(dirname "$0")/../.."
LOG=results/evals_extra.log
R="uv run python -m"
step() { local name=$1; shift; echo "EXSTEP $name start $(date +%H:%M)" >> "$LOG"
  if "$@" >> "$LOG.detail" 2>&1; then echo "EXSTEP $name ok $(date +%H:%M)" >> "$LOG"
  else echo "EXSTEP $name FAIL $(date +%H:%M)" >> "$LOG"; fi; }
step race_unseen $R eval.run_all --model race --ckpt checkpoints/race_v2 --set unseen --urgency balanced
step race_unseen_raw $R eval.run_all --model race --ckpt checkpoints/race_v2 --set unseen --urgency balanced --ablation raw_softmax
step race_unseen_noloop $R eval.run_all --model race --ckpt checkpoints/race_v2 --set unseen --urgency balanced --ablation no_loop
for s in unseen test; do
  step "base_td_$s" $R eval.run_all --model baseline --ckpt checkpoints/baseline_td --set $s --track finetuned
  step "race_td_$s" $R eval.run_all --model race --ckpt checkpoints/race_td --set $s --track finetuned --urgency balanced --ablation raw_softmax
done
echo "EXSTEP ALL_DONE $(date +%H:%M)" >> "$LOG"
