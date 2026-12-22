# Fix A: definition-swap and placeholder-name augmentation (race_td_v2)

Fine-tuned from race_v2 on td_train plus two augmented copies (definitions swapped between options;
options renamed option_a..), 3240 states, 3 epochs, lr 5e-5. Final val loss 0.837 (old race_td: 1.089).
Scores: raw_softmax ablation (accuracy equals the full loop's; the loop changes no answers, see chunked.md).
Paired McNemar z on identical questions.

| Set | race_td_v2 | race_td (old) | z vs old | Laya-td | z vs Laya |
|---|---|---|---|---|---|
| td_test | **.756** | .721 | +4.5 | .766 | −1.2 (n.s.) |
| td_long_test | .450 | .451 | −0.1 | .473 | −1.8 (n.s.) |
| td_defswap_test | **.730** | .235 | +27.8 | .567 | **+11.9** |
| test (general) | .815 | .823 (race_v2) | −4.1 | .736 | +14.6 |
| unseen | .686 | .683 (race_v2) | +1.1 | .764 | −12.2 |

Reading:
- The model now follows definitions instead of option names: defswap .235 -> .730, ahead of Laya-td by 16 points.
- Caveat: td_defswap_test applies the same kind of transformation the training augmentation used (on different
  states). It shows the model learned to read definitions, not robustness to swaps it has never seen.
- td_test gap to Laya-td shrinks from 4.5 points (z −5.0, significant) to 1 point (z −1.2, not significant).
- Small forgetting on the general test set (−0.8 points). Unseen unchanged; that gap is fix B's target.
- no_loop gives the same accuracy as the loop on all three td sets (.7565/.45/.7325).
