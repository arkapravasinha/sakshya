#!/usr/bin/env bash
# v3: continue race_v2 on the v3 mix (adds sentiment + spam), then td fine-tune with definition-swap augmentation.
set -u
cd "$(dirname "$0")/.."
LOG=results/pipeline_v3.log
R="uv run python -m"
CK=checkpoints/race_v3
TD=checkpoints/race_v3_td
step() { local name=$1; shift; echo "V3 $name start $(date +%H:%M)" >> "$LOG"
  if "$@" >> "$LOG.detail" 2>&1; then echo "V3 $name ok $(date +%H:%M)" >> "$LOG"
  else echo "V3 $name FAIL $(date +%H:%M)" >> "$LOG"; fi; }
step train $R er.train.run --model race --out $CK --init_from checkpoints/race_v2 --data data/processed_v3 \
  --lr 5e-5 --warmup 100 --lr_min_ratio 0.1 --beta2 0.95 --stable --eval_every 500 --max_steps 1500
BMS=$(python3 -c "import json;print(json.load(open('results/speed_baseline_none_val.json'))['median_ms'])")
step calibrate_b0 $R eval.calibrate --ckpt $CK --baseline_ms "$BMS"
step conf_head $R er.model.confidence --ckpt $CK
for s in test unseen td_test td_long_test td_defswap_test; do
  step "zs_raw_$s" $R eval.run_all --model race --ckpt $CK --set $s --urgency balanced --ablation raw_softmax --tag v3
done
step build_aug true
step train_td $R er.train.run --model race --out $TD --init_from $CK --data data/td_ft --train td_train_aug \
  --val td_val --epochs 3 --lr 5e-5 --warmup 10 --lr_min_ratio 0.1 --beta2 0.95 --stable --eval_every 30
step calibrate_b0_td $R eval.calibrate --ckpt $TD --baseline_ms "$BMS"
step conf_head_td $R er.model.confidence --ckpt $TD --data data/td_ft
for s in td_test td_long_test td_defswap_test test unseen; do
  step "ft_raw_$s" $R eval.run_all --model race --ckpt $TD --set $s --track finetuned --urgency balanced --ablation raw_softmax --tag v3
done
echo "V3 ALL_DONE $(date +%H:%M)" >> "$LOG"
