# Unseen sets and forgetting check

`unseen` = sciq, openbookqa, scitail, fin_sentiment, sms_spam (never trained on; 7014 questions). Race = balanced urgency.

## Unseen sets

| model | accuracy | ECE | Brier | mc_reasoning | moderation | nli | sentiment |
|---|---|---|---|---|---|---|---|
| race zero-shot (+head) | 0.683 | 0.110 | 0.405 | 0.794 | 0.824 | 0.813 | 0.439 |
| race zero-shot (raw) | 0.683 | 0.135 | 0.410 | 0.794 | 0.824 | 0.813 | 0.439 |
| race zero-shot, loop off | 0.684 | 0.109 | 0.405 | 0.793 | 0.824 | 0.813 | 0.441 |
| baseline zero-shot | 0.633 | 0.132 | 0.465 | 0.717 | 0.822 | 0.763 | 0.385 |
| race td-fine-tuned (raw) | **0.702** | 0.087 | 0.375 | 0.801 | 0.822 | 0.817 | 0.486 |
| baseline td-fine-tuned | 0.660 | 0.099 | 0.430 | 0.727 | 0.821 | 0.762 | 0.459 |
| Laya zero-shot | **0.764** | 0.048 | 0.345 | 0.712 | 0.893 | 0.805 | 0.708 |

## Forgetting check on `test` (9 seen families)

| model | before td fine-tune | after |
|---|---|---|
| race (raw) | 0.823 (ECE 0.064) | 0.820 (ECE 0.046) |
| baseline | 0.799 (ECE 0.055) | 0.800 (ECE 0.050) |

## Reading

- Race generalises better than the same-size baseline on unseen tasks: +5.0 points zero-shot, +4.2 after td fine-tuning (paired tests below). Gain comes from mc_reasoning (+7.7) and nli (+5.0).
- Laya leads overall only because of sentiment (0.708 vs 0.44); race beats Laya on mc_reasoning (+8.2) and nli (+0.8).
- Loop off: identical accuracy again (0.684 vs 0.683).
- No forgetting: td fine-tuning leaves `test` accuracy flat and improves calibration.
- Latency numbers in this file come from a shared GPU and are not comparable across rows.

## Paired tests (unseen, raw softmax)

| comparison | first right only | second right only | z |
|---|---|---|---|
| race vs baseline, zero-shot | 590 | 238 | **12.2** |
| race vs baseline, td-fine-tuned | 624 | 333 | **9.4** |
| race vs Laya, zero-shot | 714 | 1284 | −12.8 |

Race beats the same-size baseline on unseen tasks with high significance (single seed; seed variance not measured).
