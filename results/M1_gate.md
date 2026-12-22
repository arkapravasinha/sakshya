# M1 gate (Task 12)

**Verdict: FAIL** — race (`balanced`) wins 2/4 gate metrics (accuracy, paraphrase_consistency); latency 117.3 ms vs baseline 99.9 ms (SLOWER).

Rule (spec §9): beat the baseline on ≥ 2 of {accuracy, ECE, paraphrase consistency, ANLI R3} on `test`, at ≤ baseline latency. Latency = `eval/speed.py` median ms/state on `td_test`, batch 1, clean GPU.

## (a) Gate metrics on `test`

| metric | race balanced | baseline | better |
|---|---|---|---|
| accuracy | 0.823 | 0.799 | race |
| ece | 0.064 | 0.055 | baseline |
| paraphrase_consistency | 0.981 | 0.966 | race |
| anli_r3_accuracy | 0.333 | 0.344 | baseline |

## Urgency presets

| set | preset | accuracy | ECE | mean steps | escalate | median ms |
|---|---|---|---|---|---|---|
| test | careful | 0.823 | 0.064 | 1.51 | 0.061 | 48.4 |
| test | balanced | 0.823 | 0.064 | 1.31 | 0.023 | 48.0 |
| test | fast | 0.823 | 0.065 | 1.12 | 0.002 | 48.1 |
| td_test | careful | 0.466 | 0.205 | 4.20 | 0.453 | 142.0 |
| td_test | balanced | 0.466 | 0.202 | 3.50 | 0.252 | 141.1 |
| td_test | fast | 0.466 | 0.202 | 2.17 | 0.019 | 131.8 |
| td_long_test | careful | 0.330 | 0.125 | 5.47 | 0.572 | 339.0 |
| td_long_test | balanced | 0.330 | 0.120 | 4.60 | 0.310 | 336.5 |
| td_long_test | fast | 0.330 | 0.108 | 2.94 | 0.030 | 325.5 |
| td_defswap_test | careful | 0.251 | 0.314 | 4.26 | 0.461 | 142.1 |
| td_defswap_test | balanced | 0.251 | 0.315 | 3.51 | 0.230 | 139.2 |
| td_defswap_test | fast | 0.251 | 0.316 | 2.17 | 0.021 | 130.5 |

## (b) Competitive check (reported, not gated)

| set | race balanced | baseline | Laya zero-shot | Laya fine-tuned | majority |
|---|---|---|---|---|---|
| td_test | 0.466 | 0.424 | 0.363 | 0.766 | 0.461 |
| td_long_test | 0.330 | 0.354 | 0.253 | 0.473 | — |
| td_defswap_test | 0.251 | 0.270 | 0.341 | 0.567 | — |

## Speed (`td_test`, batch 1)

| model | median ms | p90 ms | tokens/state |
|---|---|---|---|
| baseline | 99.9 | 101.0 | 584 |
| race careful | 124.9 | 128.8 | 584 |
| race balanced | 117.3 | 126.6 | 584 |
| race fast | 109.2 | 121.1 | 584 |

## Urgency sweep (`td_test`)

| u | accuracy | median ms | mean steps |
|---|---|---|---|
| 0.0 | 0.466 | 141.8 | 4.20 |
| 0.05 | 0.466 | 141.8 | 4.01 |
| 0.1 | 0.466 | 141.7 | 3.76 |
| 0.15 | 0.466 | 141.0 | 3.50 |
| 0.2 | 0.466 | 140.4 | 3.21 |
| 0.25 | 0.466 | 137.9 | 2.91 |
| 0.3 | 0.466 | 135.8 | 2.64 |
| 0.35 | 0.466 | 133.4 | 2.40 |
| 0.4 | 0.466 | 131.9 | 2.17 |
| 0.45 | 0.466 | 130.3 | 1.99 |
| 0.5 | 0.466 | 128.8 | 1.84 |

![urgency curve](urgency_curve.png)
