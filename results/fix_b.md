# Fix B: sentiment and spam training data (race_v3, race_v3_td)

race_v3: race_v2 continued 1500 steps on 66k states = 31k new (sentiment3 15k, spam_detect 8k,
telegram_spam 8k; Apache-2.0 / WTFPL; 70 rows matching any test text dropped) + 35k replay of the v2 mix.
race_v3_td: race_v3 fine-tuned with fix A's augmented td data (val loss 0.842).
Scores: raw_softmax ablation. Paired McNemar z on identical questions.

## Zero-shot (race_v3)

| Set | race_v3 | race_v2 | z | Laya | z |
|---|---|---|---|---|---|
| test | .819 | .823 | −1.9 | .736 | +15.5 |
| unseen | **.820** | .683 | +24.7 | .764 | **+10.0** |
| td_test | .440 | .466 | −2.8 | .363 | +5.6 |
| td_long_test | .333 | .330 | +0.3 | .253 | +5.9 |
| td_defswap_test | .253 | .251 | +0.2 | .341 | −6.8 |

## Fine-tuned on typed-decisions (race_v3_td)

| Set | race_v3_td | race_td_v2 (fix A) | z | Laya-td | z |
|---|---|---|---|---|---|
| td_test | .750 | .756 | −1.2 | .766 | −1.9 (n.s.) |
| td_long_test | .431 | .450 | −1.7 | .473 | −3.5 |
| td_defswap_test | **.742** | .730 | +1.9 | .567 | **+12.8** |
| test | .814 | .815 | −0.4 | .736 | +14.5 |
| unseen | **.804** | .686 | +21.9 | .764 | **+7.2** |

## Where the unseen gain comes from (honest reading)

| Source | race_v2 | race_v3 | race_v3_td | Laya |
|---|---|---|---|---|
| fin_sentiment | .439 | .783 | .743 | .708 |
| sms_spam | .824 | .974 | .967 | .893 |
| sciq | .921 | .892 | .902 | .890 |
| openbookqa | .540 | .542 | .540 | .356 |
| scitail | .813 | .819 | .811 | .805 |
| sciq + openbookqa + scitail | .805 | .801 | .799 | .766 |

- The whole gain is on fin_sentiment and sms_spam. Those task types (sentiment, spam) are now in training,
  from different datasets with exact-text overlap removed. They are no longer unseen task types, only unseen
  datasets; Laya also trains on sentiment. Report them that way.
- The three sets whose task types are still untrained are unchanged (.805 -> .801) and still ahead of Laya.
- Small costs: zero-shot td_test −2.6 points (z −2.8); fine-tuned long inputs −1.9 points.
