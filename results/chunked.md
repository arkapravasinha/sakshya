# EvidenceRace v1.1: chunked reading (result: negative)

Run: `scripts/chunk_pipeline.sh`. Warm start from race_v2, `--chunked`, lr 1e-4, 4000 steps (18:45 Dec 10 to 09:11 Dec 11).
Val loss: 3.22 at step 1000, 3.13 at 2000, 3.11 at 3000, 3.08 at 4000. race_v2 reached 2.20. 37+ spike-guard skips, 0 rollbacks.

## Hypothesis tested
If each loop step reads a new chunk of the state (step t sees the question block plus chunk t of 8), then
the evidence has to build up over the steps, and accuracy should rise from step 1 to step 8.

## Accuracy by step (scripts/diag/loop_diag.py -> results/chunk_loop_diag.jsonl)

| Set | Step 1 | Step 8 | Flip A1 vs A8 | Centred abs e_t, step 1 then steps 2-8 |
|---|---|---|---|---|
| test (146 q) | .568 | .555 | 10.3% (6 fixed, 8 broken) | 1.21, then 0.044 to 0.008 |
| td_test (800 q) | .352 | .352 | 0% | 3.05, then 0.19 to 0.018 |

Accuracy does not rise. Evidence still arrives almost all at step 1, as in race_v2 (results/loop_diagnosis.md).

## Against race_v2 (balanced, accuracy)

| Set | race_v2 | chunked | chunked no_loop |
|---|---|---|---|
| test | .823 | .542 | .543 |
| td_test, zero-shot | .466 | .361 | .361 |
| td_long_test, zero-shot | .330 | .361 | .361 |
| unseen | .683 | .386 | .387 |
| td_test, fine-tuned | .721 | .490 | .486 |
| td_long_test, fine-tuned | .451 | .490 | .486 |
| td_defswap_test, fine-tuned | .235 | .488 | .481 |

Latency on td_test is 107.7 ms (race_v2: 117.3 ms). This variant has no speed mechanism, so the difference is noise.

## Why (corrected Dec 11 after checking; the first version of this section was wrong)

The first explanation said the losses reward committing at step 1, and that chunking left step 1
too little information. Two checks rule that out as the main cause:

1. **The chunked model does not read the state at all** (`scripts/diag/state_use.py`, 160 examples, 800 questions):

| Checkpoint | Set | Accuracy | State shuffled across examples | Full state at every step | Answers unchanged by shuffle |
|---|---|---|---|---|---|
| race_chunk | td_test | .352 | .352 | .352 | 100% |
| race_chunk_td | td_test | .475 | .475 | .475 | 100% |
| race_chunk_td | defswap | .481 | .470 | .479 | 94% |
| race_v2 | td_test | .455 | .378 | n/a | 74% |

   Giving it the whole state at every step changes nothing, so lack of information at step 1 is not the cause.

2. **race_v2's evidence cell does not use its cross-attention either** (`scripts/diag/xattn_ablate.py`):

| Set | Normal | State hidden from cross-attention | Cross-attention cut entirely |
|---|---|---|---|
| td_test | .455 | .458 | .458 |
| test | .849 | .842 | .849 |

**Real cause.** In race_v2, all of the evidence reaches the cell through the option slots. These are
pooled from answer-list tokens, and the backbone has already shown those tokens the whole state.
The cell's cross-attention to H, the part meant to "read evidence", carries no information. This is why
evidence shows up all at step 1 (results/loop_diagnosis.md): it comes in with the initial slots, and later
steps have no working read path. Chunked v1.1 takes option slots from the question block, which comes
before the state and so cannot see it. That cut the only working path. The cross-attention never learned
to read, so the model became state-blind: it predicts a fixed answer per question block. Fine-tuned td_test
.4895 equals the majority-class rate (.489).

The losses may still push toward committing early, but they are not why this run failed.

## Side finding (withdrawn)
The first version said the chunked model "reads definitions" because it scored .488 on definition-swap.
The model ignores the state there too (94% of answers unchanged when states are shuffled). The .488 is a
state-blind guess that depends on the question block only. race_v2 scores .235 because it relies on label
names: always answering the majority label name gives .2445. Neither model handles definition swaps.

## Verdict
Chunked reading v1.1 is negative, and it exposed a deeper problem: the EvidenceRace cell's cross-attention
is unused, even in race_v2. Until the cell is forced to read through cross-attention, with option slots
that carry no state, the loop cannot accumulate evidence, whatever the chunking or losses.
