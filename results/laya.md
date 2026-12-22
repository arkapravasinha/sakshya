# Laya comparison (measured, laya 0.5.12, seed 0)

Laya run through its own `laya.Router().predict` with default routing (zero-shot) and the
`typed-decisions` checkpoint (fine-tuned). Our adapter: `eval/laya_runner.py`. Scored with the
official typed-decisions metric definitions (`eval/run_all.py`).

| set | Laya track | accuracy | KL from gold | Brier | ECE | input tokens/state | truncated |
|---|---|---|---|---|---|---|---|
| td_test | zero-shot (base) | 0.363 | 0.572 | 0.315 | 0.173 | 225 | 0% |
| td_test | fine-tuned (typed-decisions) | 0.767 | 0.117 | 0.061 | 0.214 | 225 | 0% |
| td_long_test | zero-shot | 0.253 | 1.069 | 0.385 | 0.295 | 2,027 | 100% |
| td_long_test | fine-tuned | 0.473 | 0.359 | 0.194 | 0.036 | 2,027 | 94% |
| td_defswap_test | zero-shot | 0.341 | 0.548 | 0.301 | 0.144 | 225 | 0% |
| td_defswap_test | fine-tuned | 0.567 | 0.271 | 0.149 | 0.061 | 225 | 0% |

Reference points: Laya reported 0.362 zero-shot / 0.766 fine-tuned (our rerun reproduces both);
majority 0.461; Jev 1.13.0 reported 0.727 accuracy, ECE 0.144, Brier 0.148.

Notes
- Laya logged that a checkpoint "ships invalid temperatures" and that confidence for the affected
  entries is uncalibrated; the fine-tuned ECE (0.214) on td_test is consistent with that.
- Long states: accuracy falls 0.767 -> 0.473 (fine-tuned) as most states exceed the window it reads.
- Definition swaps (same states, options' definitions permuted, gold follows the definition):
  fine-tuned accuracy falls 0.767 -> 0.567, i.e. it partly answers from option names rather than
  the definitions it is given.
- Speed is NOT reported here: these runs shared the GPU with model training. Latency is re-measured
  with `eval/speed.py` on an idle machine.

## Snapshot 2026-12-07: baseline v2 data (best ckpt, step 4000 of 9554) vs Laya default

Same 300 val examples (seed 0) and 300 ToxicChat test examples. Ours in-distribution on val; Laya zero-shot.

| Group | n | Ours | Laya |
|---|---|---|---|
| nli | 44 | 0.80 | 0.98 |
| civil_comments | 41 | 0.93 | 0.98 |
| clinc150 | 17 | 1.00 | 0.94 |
| bool_qa | 39 | 0.77 | 0.87 |
| paraphrase | 49 | 0.92 | 0.86 |
| massive | 15 | 0.73 | 0.47 |
| banking77 | 11 | 1.00 | 0.45 |
| mc_reasoning | 45 | 0.78 | 0.27 |
| counting | 39 | 0.33 | unsupported |
| **non-count total** | 261 | **0.85** | **0.76** |
| toxic_chat (test, majority 0.933) | 300 | 0.940 | 0.933 |
| td_test (majority 0.461) | 400 | 0.415 | 0.363 |
| td_long_test | 400 | 0.333 | 0.253 |
| td_defswap_test | 400 | 0.263 | 0.341 |

## Laya per-question dumps (Task 17 prep, 2026-12-07)

Full `test` (zero-shot Laya default): accuracy 0.736; bool_qa 0.838, intent 0.74, mc_reasoning 0.325, moderation 0.952, nli 0.726 (MNLI + ANLI), paraphrase 0.829, sentiment 0.509.
ToxicChat (1000, 68 toxic): recall 0.162, precision 0.786, F1 0.268. Accuracy 0.93 hides that Laya misses 84% of toxic prompts.
Laya fine-tuned (laya_td): td_test 0.7665, td_long_test 0.473 (unchanged). Dumps: `results/*/laya*.preds.jsonl`.

## Unseen held-out sets (2026-12-07): final baseline (best ckpt, step 6000) vs Laya, both zero-shot

Neither model trained on these datasets (`data/processed/unseen.jsonl`, 7,014 examples).

| Set | n | Majority | Baseline | Laya |
|---|---|---|---|---|
| SciQ | 1000 | 0.25 | 0.827 | **0.890** |
| OpenBookQA | 500 | 0.25 | **0.496** | 0.356 |
| SciTail | 2126 | 0.604 | 0.763 | **0.805** |
| Financial sentiment | 2388 | 0.656 | 0.385 | **0.708** |
| SMS spam | 1000 | 0.851 | 0.822 | **0.893** |
| **Macro accuracy** | | | 0.659 | **0.730** |
| Spam recall / precision / F1 | 149 spam | | 0.007 / 0.032 / 0.011 | 0.966 / 0.585 / 0.729 |
| ECE (all) | | | 0.132 | **0.048** |

Laya wins 4 of 5. Baseline gaps: no sentiment family in our training mix (SST-2 is eval-only), and spam is a new concept (baseline almost never answers "spam"). Baseline wins OpenBookQA (multi-step reasoning).

## Final baseline (best ckpt, step 6000) vs Laya — full test and typed-decisions (2026-12-07)

| Set | Baseline | Laya zero-shot | Laya fine-tuned |
|---|---|---|---|
| test (9.9k, mixed) | **0.799** (ECE 0.055) | 0.736 (ECE 0.054) | — |
| td_test (majority 0.461) | 0.424 | 0.363 | **0.766** |
| td_long_test | 0.354 | 0.253 | **0.473** |
| td_defswap_test | 0.270 | 0.341 | **0.567** |

test by family (baseline / Laya): bool_qa 0.735 / 0.838, intent 0.917 / 0.74, mc_reasoning 0.685 / 0.325, moderation 0.942 / 0.952, nli 0.591 / 0.726 (incl. ANLI, eval-only), paraphrase 0.953 / 0.829, sentiment (SST-2, eval-only) 0.845 / 0.509. Counting exact match (baseline only): 0.365.
ToxicChat (68 toxic of 1000): baseline recall 0.162 / precision 0.688 / F1 0.262; Laya 0.162 / 0.786 / 0.268.

## Race snapshot at step 2000 (2026-12-07, 21% of training)

Race checkpoint `checkpoints/race_snap2000` (val loss 2.635), b0 = 3.0 uncalibrated, default urgency, no confidence head. Baseline = final best checkpoint (step 6000). Laya = zero-shot dumps. Same 300 val / 300 ToxicChat samples (seed 0) and full td sets. Small per-family n: differences under ~0.1 on n<50 are noise. Run while training shared the GPU.

| set / family | n | race@2000 | baseline final | Laya |
|---|---|---|---|---|
| paraphrase | 49 | 0.878 | 0.918 | 0.857 |
| mc_reasoning | 45 | 0.689 | 0.733 | 0.267 |
| bool_qa | 39 | 0.923 | 0.846 | 0.872 |
| nli | 44 | 0.818 | 0.795 | 0.977 |
| clinc150 | 17 | 1.000 | 1.000 | 0.941 |
| banking77 | 11 | 0.727 | 0.818 | 0.455 |
| massive | 15 | 0.600 | 0.800 | 0.467 |
| civil_comments | 41 | 0.927 | 0.951 | 0.976 |
| counting | 39 | 0.256 | 0.308 | — |
| toxic_chat | 300 | 0.937 | 0.933 | 0.933 |
| td_test | 400 | 0.446 | 0.424 | 0.363 |
| td_long_test | 400 | 0.307 | 0.354 | 0.253 |
| td_defswap_test | 400 | 0.250 | 0.270 | 0.341 |
Val300 weighted accuracy (excluding counting, which Laya lacks): race 0.835, baseline 0.854, Laya 0.762. Race: mean 2.9 internal steps per question, 13.3% escalated, median 60 ms per state (under training load).

## Race (fixed re-run, race_v2) at step 7000 vs step 2000, baseline, Laya

Checkpoint `checkpoints/race_v2_s7000` (best val 2.219). Re-run after the first race run diverged at step ~3825:
warmup + cosine LR (peak 1e-4 -> 1e-5), AdamW beta2 0.95, spike guard, rollback (b14936d). Note the baseline used
constant LR 2e-4, so hyperparameters differ. b0 = 3.0 (uncalibrated), default urgency. Same eval script and samples
as the step-2000 snapshot. Timing measured while training shared the GPU.

| set / family | n | race@7000 | race@2000 | baseline final | Laya |
|---|---|---|---|---|---|
| paraphrase | 49 | 0.939 | 0.878 | 0.918 | 0.857 |
| mc_reasoning | 45 | 0.822 | 0.689 | 0.733 | 0.267 |
| bool_qa | 39 | 0.872 | 0.923 | 0.846 | 0.872 |
| nli | 44 | 0.818 | 0.818 | 0.795 | 0.977 |
| clinc150 | 17 | 0.941 | 1.000 | 1.000 | 0.941 |
| banking77 | 11 | 1.000 | 0.727 | 0.818 | 0.455 |
| massive | 15 | 0.667 | 0.600 | 0.800 | 0.467 |
| civil_comments | 41 | 0.927 | 0.927 | 0.951 | 0.976 |
| toxic_chat | 300 | 0.937 | 0.937 | 0.933 | 0.933 |
| **mean of the 9 above (unweighted)** | | **0.880** | 0.833 | 0.866 | 0.749 |
| counting | 39 | 0.410 | 0.256 | 0.308 | — |
| td_test | 400 | **0.468** | 0.446 | 0.424 | 0.363 |
| td_long_test | 400 | 0.309 | 0.307 | **0.354** | 0.253 |
| td_defswap_test | 400 | 0.241 | 0.250 | 0.270 | **0.341** |

Race behaviour: mean 1.96 steps per question (2.9 at step 2000), escalation 5.7% (13.3%), median 96 ms (GPU shared).
