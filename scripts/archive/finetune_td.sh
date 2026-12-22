#!/usr/bin/env bash
# Task 15: fine-tune race and baseline on td_train (90%), head on the 10% held out, eval finetuned track.
set -u
cd "$(dirname "$0")/../.."
LOG=results/finetune_td.log
R="uv run python -m"
D=data/td_ft
step() { local name=$1; shift; echo "FTSTEP $name start $(date +%H:%M)" >> "$LOG"
  if "$@" >> "$LOG.detail" 2>&1; then echo "FTSTEP $name ok $(date +%H:%M)" >> "$LOG"
  else echo "FTSTEP $name FAIL $(date +%H:%M)" >> "$LOG"; fi; }
FT="--data $D --train td_train --val td_val --epochs 3 --lr 5e-5 --warmup 10 --lr_min_ratio 0.1 --beta2 0.95 --stable --eval_every 30"
step train_race $R er.train.run --model race --out checkpoints/race_td --init_from checkpoints/race_v2 $FT
step train_baseline $R er.train.run --model baseline --out checkpoints/baseline_td --init_from checkpoints/baseline $FT
BMS=$(python3 -c "import json;print(json.load(open('results/speed_baseline_none_val.json'))['median_ms'])")
step calibrate_b0 $R eval.calibrate --ckpt checkpoints/race_td --baseline_ms "$BMS"
step conf_head $R er.model.confidence --ckpt checkpoints/race_td --data $D
for s in td_test td_long_test td_defswap_test; do
  step "base_$s" $R eval.run_all --model baseline --ckpt checkpoints/baseline_td --set $s --track finetuned
  for u in careful balanced fast; do
    step "race_${u}_$s" $R eval.run_all --model race --ckpt checkpoints/race_td --set $s --track finetuned --urgency $u
  done
  step "race_raw_$s" $R eval.run_all --model race --ckpt checkpoints/race_td --set $s --track finetuned --urgency balanced --ablation raw_softmax
  step "race_noloop_$s" $R eval.run_all --model race --ckpt checkpoints/race_td --set $s --track finetuned --urgency balanced --ablation no_loop
done
echo "FTSTEP ALL_DONE $(date +%H:%M)" >> "$LOG"
