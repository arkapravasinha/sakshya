#!/usr/bin/env bash
# After a passed M1 gate: Task 13 (confidence head), Task 16 (eval-only ablations), Task 17 (matched escalation).
# Progress lines "P2STEP <name> ok|FAIL" go to results/phase2.log.
set -u
cd "$(dirname "$0")/../.."
CK=checkpoints/race_v2
LOG=results/phase2.log
R="uv run python -m"
step() { local name=$1; shift; echo "P2STEP $name start $(date +%H:%M)" >> "$LOG"
  if "$@" >> "$LOG.detail" 2>&1; then echo "P2STEP $name ok $(date +%H:%M)" >> "$LOG"
  else echo "P2STEP $name FAIL $(date +%H:%M)" >> "$LOG"; fi; }

# Task 13: confidence head on calib, then with-head vs raw_softmax
step conf_head_train $R er.model.confidence --ckpt $CK
for s in td_test test td_long_test; do
  step "head_$s" $R eval.run_all --model race --ckpt $CK --set $s --urgency balanced
  step "raw_softmax_$s" $R eval.run_all --model race --ckpt $CK --set $s --urgency balanced --ablation raw_softmax
done
# Task 16: eval-only ablations (no_consistency needs a retrain; not here)
for a in no_loop no_mem no_urgency; do
  for s in td_test test; do step "abl_${a}_$s" $R eval.run_all --model race --ckpt $CK --set $s --urgency balanced --ablation $a; done
done
# Task 17: race (balanced, head) vs baseline + threshold and Laya + threshold
for s in td_test td_long_test; do
  step "esc_$s" $R eval.escalation_compare --race results/$s/race_zeroshot_none_balanced.preds.jsonl \
    --ref results/$s/baseline_zeroshot_none_none.preds.jsonl results/$s/laya_td_finetuned_none_none.preds.jsonl \
    --out results/escalation_$s
done
step esc_test $R eval.escalation_compare --race results/test/race_zeroshot_none_balanced.preds.jsonl \
  --ref results/test/baseline_zeroshot_none_none.preds.jsonl results/test/laya_zeroshot_none_none.preds.jsonl \
  --out results/escalation_test
echo "P2STEP ALL_DONE $(date +%H:%M)" >> "$LOG"
