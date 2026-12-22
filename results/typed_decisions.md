# Typed-decisions (Task 15): zero-shot and fine-tuned tracks

Fine-tuned track: race (from race_v2) and baseline (from baseline) each fine-tuned on the same 90% of `td_train` (1080 states, seed-0 split; 120 held out as val and as the confidence head's calib set), 3 epochs, lr 5e-5, warmup 10, cosine to 0.1×, β2 0.95, spike guard on. Identical settings for both. Single seed. 2000 questions per test set. Gold labels are teacher-model agreement, not human labels.

## td_test

| track | model | accuracy | Brier | ECE | KL | ms/state | tokens/state | mean steps | escalate |
|---|---|---|---|---|---|---|---|---|---|
| fine-tuned | **race (raw softmax)** | **0.721** | 0.072 | 0.129 | 0.132 | 134.7 | 719 | 2.68 | 0.117 |
| fine-tuned | race + head, careful | 0.721 | 0.144 | 0.082 | — | 148.1 | 719 | 4.13 | 0.380 |
| fine-tuned | race + head, balanced | 0.721 | 0.145 | 0.084 | — | 140.6 | 719 | 2.68 | 0.117 |
| fine-tuned | race + head, fast | 0.721 | 0.146 | 0.085 | — | 130.4 | 719 | 1.64 | 0.011 |
| fine-tuned | race, loop off | 0.721 | 0.146 | 0.084 | — | 126.1 | 719 | 1.00 | 0.369 |
| fine-tuned | baseline | 0.715 | 0.078 | 0.128 | 0.140 | 114.6 | 719 | — | — |
| fine-tuned | Laya td-finetuned (rerun) | 0.766 | 0.061 | 0.214 | — | 175.1 | — | — | — |
| fine-tuned | Laya (reported) | 0.766 | — | — | — | — | — | — | — |
| zero-shot | race balanced (+head) | 0.466 | 0.243 | 0.125 | — | 148.9 | — | 3.50 | 0.252 |
| zero-shot | baseline | 0.424 | 0.273 | 0.095 | — | 213.7 | — | — | — |
| zero-shot | Laya (rerun) | 0.363 | 0.315 | 0.173 | — | 178.5 | — | — | — |
| zero-shot | Jev 1.13.0 (reported) | 0.727 | 0.148 | 0.144 | 1.442 | — | — | — | — |
| — | majority / random | 0.461 / 0.318 | | | | | | | |

## td_long_test and td_defswap_test (fine-tuned track)

| set | model | accuracy | Brier | ECE | ms/state | Laya truncation |
|---|---|---|---|---|---|---|
| td_long_test | race (raw) | **0.451** | 0.241 | 0.103 | 330.0 | — |
| td_long_test | race + head | 0.451 | 0.377 | 0.308 | 336.7 | — |
| td_long_test | baseline | 0.431 | 0.214 | 0.073 | 299.1 | — |
| td_long_test | Laya td-finetuned | 0.473 | 0.194 | 0.036 | 506.0 | 0.94 |
| td_defswap_test | race (raw) | 0.235 | 0.412 | 0.319 | 136.0 | — |
| td_defswap_test | baseline | 0.242 | 0.411 | 0.319 | 115.1 | — |
| td_defswap_test | Laya td-finetuned | **0.567** | 0.149 | 0.061 | 170.9 | — |

## Race vs baseline, paired (raw softmax, fine-tuned)

| set | race right only | baseline right only | z |
|---|---|---|---|
| td_test | 131 | 120 | 0.69 |
| td_long_test | 309 | 270 | 1.62 |
| td_defswap_test | 128 | 143 | −0.91 |

None significant at 95%.

## Reading

- Fine-tuning lifts race 0.466 → **0.721** on td_test, level with Jev's reported zero-shot 0.727 and 4.5 points under Laya fine-tuned (0.766). Raw-softmax race beats Jev's reported Brier (0.072 vs 0.148) and ECE (0.129 vs 0.144); Laya still has the best Brier (0.061).
- Race vs the same-size baseline after identical fine-tuning: +0.6 (td_test), +2.0 (td_long), −0.7 (defswap); **no difference is significant**. The zero-shot lead (+4.2 on td_test) mostly closes once both see td_train.
- Loop off again gives identical accuracy (0.721), 10% faster; the loop only lowers escalation (36.9% → 11.7%).
- Confidence head (trained on only 120 held-out states) helps ECE on td_test (0.129 → 0.084) but doubles Brier there and badly hurts long and defswap (ECE 0.10 → 0.31). **Use raw softmax for the fine-tuned track.**
- Definition-swap: race and baseline both near 0.24 after fine-tuning (below zero-shot 0.25–0.27); they learn label names rather than reading the swapped definitions. Laya keeps 0.567. Biggest open weakness.
