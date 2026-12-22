#!/usr/bin/env bash
# Task 12 (M1 gate) pipeline: waits for race_v2 training to finish, then runs every measurement the gate needs.
# Each step logs "M1STEP <name> ok|FAIL" to results/m1_gate.log so progress can be streamed.
set -u
cd "$(dirname "$0")/../.."
CK=checkpoints/race_v2
LOG=results/m1_gate.log
step() { local name=$1; shift; echo "M1STEP $name start $(date +%H:%M)" >> "$LOG"
  if "$@" >> "$LOG.detail" 2>&1; then echo "M1STEP $name ok $(date +%H:%M)" >> "$LOG"
  else echo "M1STEP $name FAIL $(date +%H:%M)" >> "$LOG"; fi; }

until grep -qE '"kind": "(done|diverged)"' $CK/progress.jsonl 2>/dev/null; do
  pgrep -f "out checkpoints/race_v2" >/dev/null || { sleep 90; pgrep -f "out checkpoints/race_v2" >/dev/null || break; }
  sleep 120
done
echo "M1STEP training_ended $(tail -1 $CK/progress.jsonl | cut -c1-200)" >> "$LOG"

R="uv run python -m"
# clean-GPU speed: baseline on val (for b0 calibration) and on td_test
step speed_baseline_val $R eval.speed --model baseline --ckpt checkpoints/baseline --set val
step speed_baseline_td  $R eval.speed --model baseline --ckpt checkpoints/baseline --set td_test
BMS=$(python3 -c "import json;print(json.load(open('results/speed_baseline_none_val.json'))['median_ms'])")
step calibrate_b0 $R eval.calibrate --ckpt $CK --baseline_ms "$BMS"
for s in test td_test td_long_test td_defswap_test; do
  step "race_balanced_$s" $R eval.run_all --model race --ckpt $CK --set $s --urgency balanced
done
for s in test td_test td_long_test td_defswap_test; do
  for u in careful fast; do step "race_${u}_$s" $R eval.run_all --model race --ckpt $CK --set $s --urgency $u; done
done
for u in careful balanced fast; do step "speed_race_$u" $R eval.speed --model race --ckpt $CK --set td_test --urgency $u; done
for u in 0.0 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5; do
  step "sweep_$u" $R eval.run_all --model race --ckpt $CK --set td_test --urgency $u
done
echo "M1STEP ALL_DONE $(date +%H:%M)" >> "$LOG"
