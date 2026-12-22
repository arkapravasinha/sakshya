# Sakshya vs Laya 0.5.12 (Dec 20)

Same questions and the same scoring script (`eval/run_all.py`). Paired z (McNemar) is computed from
per-question correctness, with output in `results/paired_vs_laya.jsonl` (`scripts/diag/paired_vs_laya.py` now compares v4).
The Laya reruns (`laya-rerun_*`, `laya_td-rerun_*`) reproduce the original Laya scores exactly. They exist
only because the first runs kept no per-question file. One seed.

## Accuracy

| Set | Track | Sakshya | Laya | Sakshya only right | Laya only right | z |
|---|---|---|---|---|---|---|
| test (9 families) | zero-shot | **.823** | .736 | 1497 | 725 | +16.4 |
| unseen (5 sets) | zero-shot | .683 | **.764** | 714 | 1284 | −12.8 |
| td_test | zero-shot | **.466** | .363 | 502 | 297 | +7.3 |
| td_long_test | zero-shot | **.330** | .253 | 371 | 217 | +6.4 |
| td_defswap_test | zero-shot | .251 | **.341** | 272 | 452 | −6.7 |
| td_test | fine-tuned | .721 | **.766** | 126 | 218 | −5.0 |
| td_long_test | fine-tuned | .451 | .473 | 318 | 363 | −1.7 |
| td_defswap_test | fine-tuned | .235 | **.567** | 98 | 761 | −22.6 |

Caveats: Sakshya trained on the 9 `test` families and Laya did not. Majority-class accuracy on td_test is .461.

## Speed (idle Apple M4 Max, batch 1, median of 100 states after 10 warm-up)

| Model | td_test ms | tokens | td_long ms | tokens | td_long truncated |
|---|---|---|---|---|---|
| Sakshya | 121.3 | 584 | 352.7 | 2006 | 0% |
| Sakshya-td | 127.1 | 584 | 346.7 | 2006 | 0% |
| Same-size baseline | 98.3 | 584 | 299.3 | 2006 | 0% |
| Laya | 82.1 | 106 | 195.2 | 2038 | 100% |
| Laya-td | 82.2 | 106 | 392.7 | — | 91% |

Files: `results/speed_*-idle*.json`.
