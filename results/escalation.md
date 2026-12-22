# Matched-rate escalation (Task 17) — race_v2 balanced + confidence head

Each reference model escalates its least-confident items at the race's escalation rate; compare error on the items kept for automation. Bootstrap 95% CI on (race − ref) automated error. Claim holds on a set only if race error is lower than **both** references with the CI excluding 0.

| set | escalate rate | reference | race auto-error | ref auto-error | diff [95% CI] | AURC race / ref | holds vs ref |
|---|---|---|---|---|---|---|---|
| test | 0.023 | baseline | 0.167 | 0.190 | −0.023 [−0.029, −0.016] | 0.055 / 0.063 | yes |
| test | 0.023 | Laya zero-shot | 0.167 | 0.252 | −0.085 [−0.095, −0.075] | 0.055 / 0.108 | yes |
| td_test | 0.252 | baseline | 0.506 | 0.539 | −0.033 [−0.054, −0.014] | 0.491 / 0.497 | yes |
| td_test | 0.252 | Laya td-finetuned | 0.506 | 0.166 | +0.340 [+0.309, +0.369] | 0.491 / 0.101 | no |
| td_long_test | 0.310 | baseline | 0.664 | 0.617 | +0.046 [+0.014, +0.077] | 0.580 / 0.544 | no |
| td_long_test | 0.310 | Laya td-finetuned | 0.664 | 0.462 | +0.202 [+0.165, +0.238] | 0.580 / 0.400 | no |

## Verdict

- **test: claim holds** (beats baseline and Laya zero-shot, both CIs exclude 0).
- **td_test: fails** — beats the baseline, but Laya fine-tuned on td_train is far better; race has not been fine-tuned (Task 15).
- **td_long_test: fails** — worse than the baseline too.
