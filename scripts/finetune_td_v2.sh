#!/usr/bin/env bash
# Fix for definition-swap and fine-tuned gaps: td fine-tune on td_train + definition swaps + placeholder names.
set -u
cd "$(dirname "$0")/.."
LOG=results/finetune_td_v2.log
R="uv run python -m"
D=data/td_ft
CK=checkpoints/race_td_v2
T="--tag v2"
step() { local name=$1; shift; echo "FT2 $name start $(date +%H:%M)" >> "$LOG"
  if "$@" >> "$LOG.detail" 2>&1; then echo "FT2 $name ok $(date +%H:%M)" >> "$LOG"
  else echo "FT2 $name FAIL $(date +%H:%M)" >> "$LOG"; fi; }
step train $R er.train.run --model race --out $CK --init_from checkpoints/race_v2 --data $D --train td_train_aug \
  --val td_val --epochs 3 --lr 5e-5 --warmup 10 --lr_min_ratio 0.1 --beta2 0.95 --stable --eval_every 30
BMS=$(python3 -c "import json;print(json.load(open('results/speed_baseline_none_val.json'))['median_ms'])")
step calibrate_b0 $R eval.calibrate --ckpt $CK --baseline_ms "$BMS"
step conf_head $R er.model.confidence --ckpt $CK --data $D
for s in td_test td_long_test td_defswap_test; do
  step "raw_$s" $R eval.run_all --model race --ckpt $CK --set $s --track finetuned --urgency balanced --ablation raw_softmax $T
  step "noloop_$s" $R eval.run_all --model race --ckpt $CK --set $s --track finetuned --urgency balanced --ablation no_loop $T
done
step raw_test $R eval.run_all --model race --ckpt $CK --set test --track finetuned --urgency balanced --ablation raw_softmax $T
step raw_unseen $R eval.run_all --model race --ckpt $CK --set unseen --track finetuned --urgency balanced --ablation raw_softmax $T
echo "FT2 ALL_DONE $(date +%H:%M)" >> "$LOG"
