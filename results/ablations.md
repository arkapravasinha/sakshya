# Ablations (Task 16, eval-only) — race_v2, balanced, with confidence head

No retraining: each ablation switches a part off at inference (`no_mem` = memory slots lesioned). `no_consistency` needs a retrain and is not here.

| set | variant | accuracy | ECE | Brier | mean steps | escalate | median ms |
|---|---|---|---|---|---|---|---|
| td_test | full | 0.466 | 0.125 | 0.243 | 3.50 | 0.252 | 148.9 |
| td_test | no_loop (1 step) | 0.467 | 0.125 | 0.242 | 1.00 | 0.425 | 127.0 |
| td_test | no_mem | 0.465 | 0.151 | 0.261 | 3.28 | 0.223 | 149.2 |
| td_test | no_urgency | 0.466 | 0.126 | 0.243 | 4.20 | 0.453 | 151.2 |
| test | full | 0.823 | 0.090 | 0.279 | 1.31 | 0.023 | 49.2 |
| test | no_loop (1 step) | 0.824 | 0.092 | 0.279 | 1.00 | 0.059 | 49.0 |
| test | no_mem | 0.824 | 0.107 | 0.288 | 1.26 | 0.019 | 48.7 |
| test | no_urgency | 0.823 | 0.090 | 0.279 | 1.51 | 0.061 | 49.3 |

## Reading

- **Loop: no accuracy effect.** One step gives the same answers (td_test 0.467 vs 0.466; test 0.824 vs 0.823) and is ~15% faster. What the extra steps buy is *fewer escalations* (td_test 42.5% → 25.2%) at the same accuracy: later steps resolve races that step 1 leaves under the bound. The "deliberation improves the decision" claim is **not supported**; "deliberation decides when to stop asking for help" is.
- **Memory: calibration, not accuracy.** Lesioning the 8 memory slots keeps accuracy but worsens ECE (td_test 0.125 → 0.151, test 0.090 → 0.107) and Brier.
- **Urgency: speed/escalation knob.** Same accuracy; urgency cuts mean steps 4.2 → 3.5 and escalation 45% → 25%.
- Single seed; differences of ±0.002 accuracy are noise.
