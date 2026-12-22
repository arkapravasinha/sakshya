#!/usr/bin/env bash
# EvidenceRace v1.1 (chunked reading): warm-start training from race_v2, then the full evaluation.
# Progress lines "CHSTEP <name> start|ok|FAIL" go to results/chunk_pipeline.log.
set -u
cd "$(dirname "$0")/../.."
LOG=results/chunk_pipeline.log
R="uv run python -m"
CK=checkpoints/race_chunk
LR=${LR:-1e-4}
T="--tag chunk"
step() { local name=$1; shift; echo "CHSTEP $name start $(date +%H:%M)" >> "$LOG"
  if "$@" >> "$LOG.detail" 2>&1; then echo "CHSTEP $name ok $(date +%H:%M)" >> "$LOG"
  else echo "CHSTEP $name FAIL $(date +%H:%M)" >> "$LOG"; fi; }

step train $R er.train.run --model race --chunked --init_from checkpoints/race_v2 --out $CK \
  --lr $LR --warmup 200 --lr_min_ratio 0.1 --beta2 0.95 --stable --eval_every 1000 --max_steps 4000
grep -q '"kind": "diverged"' $CK/progress.jsonl && { echo "CHSTEP DIVERGED" >> "$LOG"; exit 1; }

step loop_diag bash -c "uv run python scripts/diag/loop_diag.py $CK 2>/dev/null | grep '^{' > results/chunk_loop_diag.jsonl"
BMS=$(python3 -c "import json;print(json.load(open('results/speed_baseline_none_val.json'))['median_ms'])")
step calibrate_b0 $R eval.calibrate --ckpt $CK --baseline_ms "$BMS"
for s in test td_test td_long_test td_defswap_test unseen; do
  step "bal_$s" $R eval.run_all --model race --ckpt $CK --set $s --urgency balanced $T
done
for s in test td_test td_long_test unseen; do
  step "noloop_$s" $R eval.run_all --model race --ckpt $CK --set $s --urgency balanced --ablation no_loop $T
done
for u in careful fast; do step "${u}_td_test" $R eval.run_all --model race --ckpt $CK --set td_test --urgency $u $T; done
step speed_balanced $R eval.speed --model race --ckpt $CK --set td_test --urgency balanced $T

# typed-decisions fine-tune, same recipe as race_td / baseline_td
step train_td $R er.train.run --model race --chunked --out ${CK}_td --init_from $CK --data data/td_ft --train td_train \
  --val td_val --epochs 3 --lr 5e-5 --warmup 10 --lr_min_ratio 0.1 --beta2 0.95 --stable --eval_every 30
step calibrate_b0_td $R eval.calibrate --ckpt ${CK}_td --baseline_ms "$BMS"
for s in td_test td_long_test td_defswap_test; do
  step "ft_$s" $R eval.run_all --model race --ckpt ${CK}_td --set $s --track finetuned --urgency balanced $T
  step "ft_noloop_$s" $R eval.run_all --model race --ckpt ${CK}_td --set $s --track finetuned --urgency balanced --ablation no_loop $T
done
echo "CHSTEP ALL_DONE $(date +%H:%M)" >> "$LOG"
