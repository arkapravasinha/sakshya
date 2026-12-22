# Research audit (Dec 12): each claim in the paper draft against the measured evidence

Sources: results/*.md, the Dec 11 ablations (scripts/diag/state_use.py, xattn_ablate.py). Single seed throughout.

## Not supported, or contradicted

| # | Paper claim | Evidence | Status |
|---|---|---|---|
| 1 | Decisions come from an evidence race: options build up evidence over internal steps | The cell's cross-attention carries no information. Cutting it leaves accuracy unchanged (td_test .455 vs .458, test .849 vs .849). All evidence enters through the option slots at step 1. Loop off gives the same accuracy everywhere (test .824/.823, td_test .467/.466, unseen .684/.683, fine-tuned .721/.721). | **Contradicted** |
| 2 | Urgency u trades latency for accuracy | Accuracy is identical for careful, balanced and fast on every set. Urgency changes only steps and escalation rate. | **Contradicted** (it is an escalation dial) |
| 3 | Can spend more compute on hard inputs | Extra steps change 0 to 0.6% of answers. | **Contradicted** |
| 4 | Fast: competitive latency | M1 gate FAIL. Race 117 ms vs baseline 100 ms on td_test. Loop off saves ~15%. | **Not supported** |
| 5 | Neuro mapping: parietal accumulation, collapsing bound | Accumulation does not happen (see 1). The bound only sets when to stop and escalate. | **Not supported** as a mechanism |
| 6 | Zero-shot typed decisions vs Jev (.727) | Race .466 against majority-class .461, so about no skill. Jev reports .727. | **Far behind** |
| 7 | Fine-tuned vs Laya (.766) | Race .721, baseline .715 (difference not significant), Laya .766. | **Behind Laya; no gain over baseline** |
| 8 | Robust to definition swaps | Race .235, below the label-name heuristic (.2445). It answers from option names. Laya .567. | **Fails** |
| 9 | Long inputs | Race .330 vs baseline .354, both zero-shot. | **Worse than baseline** |
| 10 | Confidence head improves calibration | Helps zero-shot typed decisions (ECE .202 to .125). Hurts on test (.064 to .090) and on fine-tuned td (Brier .072 to .145). Baseline is best-calibrated on test. | **Mixed** |
| 11 | Conflict-based escalation beats references | Holds on test only. Fails on td_test against Laya fine-tuned, and on td_long against the baseline too. | **Partial** |
| 12 | Chunked reading (v1.1) fixes the loop | State-blind model; test .542, td_test .361. | **Negative** |

## Supported

| Finding | Evidence | Caveat |
|---|---|---|
| Race beats same-size baseline on seen tasks | test .823 vs .799 | The cause is not the race (see 1). Likely option pooling, option-to-option attention in the cell, or the loss. Untested. |
| Better generalisation to unseen tasks | .683 vs .633 zero-shot (z 12.2); .702 vs .660 fine-tuned (z 9.4) | Same caveat. Laya .764 is still ahead. |
| Counting | exact match .512 vs baseline .365 | Memory slots add only ~1.5 pts (.497 without). The gain is mostly the numerosity head. |
| Paraphrase consistency | .981 vs .966 | Small |
| No forgetting after td fine-tune | test .823 to .820 | |
| Memory slots help calibration | ECE .125 to .151 when lesioned (td_test) | Small; one seed |

## Process and validity issues
- Single seed for every comparison. Many differences under 1 point are noise.
- typed-decisions gold labels come from teacher-model agreement, not humans.
- Several latency numbers were measured on a shared GPU. Only eval/speed.py runs on an idle machine count.
- 34 \TBD and several \TODO markers remain in paper/sections. The abstract and introduction still state claims 1 to 5 as results.
- The loop diagnosis (Dec 10) blamed the losses and identical inputs per step. The Dec 11 ablation shows the decisive cause is that the cross-attention read path is dead.

## Honest summary
What exists now is a Qwen3-0.6B + LoRA model with option-slot pooling, a small transformer over the options,
a counting head and an escalation rule. It beats a same-size linear-head baseline on seen and unseen tasks, and
on counting. The defining idea, evidence accumulated over internal steps, is not working, and the paper's
headline mechanism and its neuroscience framing are not backed by the measurements.
