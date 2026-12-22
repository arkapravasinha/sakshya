# Why the evidence loop does not change answers (race_v2)

`scripts/diag/loop_diag.py`: full 8 steps, no early stop, 146 `test` and 800 `td_test` questions. Evidence `e_t` is centred within each question (softmax ignores a shared shift).

| measure | test | td_test |
|---|---|---|
| accuracy of argmax A_t, t=1..8 | 0.849 at every step | 0.454 → 0.456 → 0.455 … 0.455 |
| answer differs between A_1 and A_8 | 0.0% | 0.6% (2 fixed, 1 broken) |
| size of step-1 evidence, centred | 4.92 | 1.37 |
| size of step-2 evidence | 0.070 (70× smaller) | 0.059 (23× smaller) |
| size of step-8 evidence | 0.005 | 0.003 |
| cos(e_2, e_1) | −0.15 | −0.92 |

## Root cause

1. **All the evidence arrives at step 1.** Later steps add evidence one to three orders of magnitude smaller, so A_8 ≈ A_1 and the answer cannot change. On td_test the later increments point *against* step 1 (cos −0.92): they only shave the margin (a confidence correction), never reorder options.
2. **Nothing new to accumulate.** The backbone runs once; every step cross-attends to the same H. A drift-diffusion race integrates *new noisy samples* over time; here each "sample" is the same deterministic read, so the best a step can do is repeat step 1. The loop adds compute, not information.
3. **Training rewards front-loading.** Deep supervision scores every A_t, including A_1, so a large e_1 lowers every term at once. The commit penalty (λ·Σ|e_t| for t ≥ 2 once the gold option leads A_{t−1} by ≥ 2) then explicitly pushes later evidence to zero, and with |e_1| ≈ 5 that condition holds for most questions.

## Consequence

Step count only changes whether the margin clears the collapsing bound (escalation), not which option wins: exactly what the ablations show (loop off = same accuracy, more escalation).

## Update (Dec 11)
Cause 2 above is the decisive one. The cell's cross-attention carries no information: hiding the state
from it, or cutting it entirely, leaves race_v2's accuracy unchanged (td_test .455 vs .458; test .849 vs .849).
See results/chunked.md and scripts/diag/xattn_ablate.py.
