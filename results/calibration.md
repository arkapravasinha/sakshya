# Confidence head (Task 13) — race_v2 balanced

Head trained on `calib` only; it rescales the chosen option's probability and (after fix e231ecd) never changes the answer.

| set | variant | accuracy | ECE | Brier |
|---|---|---|---|---|
| test | raw softmax | 0.823 | **0.064** | **0.256** |
| test | head | 0.823 | 0.090 | 0.279 |
| test | baseline | 0.799 | 0.055 | 0.286 |
| td_test | raw softmax | 0.466 | 0.202 | 0.316 |
| td_test | head | 0.466 | **0.125** | **0.243** |
| td_test | baseline | 0.424 | 0.095 | 0.273 |
| td_long_test | raw softmax | 0.330 | 0.120 | 0.272 |
| td_long_test | head | 0.330 | **0.030** | **0.239** |
| td_long_test | baseline | 0.354 | 0.118 | 0.271 |

Jev reference (its own report, different data): ECE 0.144, Brier 0.148. Race+head on td_test: ECE 0.125 (lower), Brier 0.243 (higher).

## Reading

- The head helps on typed-decision sets (td_test ECE −38%, td_long_test −75%) and hurts on the 9-set `test` mix (0.064 → 0.090). A per-family switch (head only for typed decisions) would take the best of both; not done.
- Baseline is still best-calibrated on `test` and `td_test`.
- `escalate_tau` not tuned: escalation uses the race conflict score, not the head.
- Note: `results/M1_gate.md` was computed before the head existed (raw softmax); the gate verdict is unchanged either way.
