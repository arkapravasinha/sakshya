# Results

Start with [`v4.md`](v4.md), which covers the released models. Everything is from one training seed.

| File | What it covers |
|---|---|
| [`v4.md`](v4.md) | **Current release:** definitions and long-input training |
| [`fix_b.md`](fix_b.md) | v3: sentiment and spam training data |
| [`fix_a.md`](fix_a.md) | v2 fine-tune: definition-swap training data |
| [`laya_benchmark.md`](laya_benchmark.md) | v2 against Laya, including speed and counting |
| [`research_audit.md`](research_audit.md) | Which original claims held up (written before v3 and v4) |
| [`loop_diagnosis.md`](loop_diagnosis.md) | Why the multi-step loop does not change answers |
| [`chunked.md`](chunked.md) | A failed attempt to fix the loop |
| [`ablations.md`](ablations.md), [`calibration.md`](calibration.md), [`escalation.md`](escalation.md), [`generalisation.md`](generalisation.md) | Studies of the v2 model |

**Run names:** `race-v4` is the released Sakshya. `race`, `race-chunk`, `race-v2` and `race-v3` are earlier versions, and
`baseline` is a plain head on the same base model.

**Raw files:** only the write-ups and charts are in this repo. `eval/run_all.py` writes the per-question records
(`*.preds.jsonl`) and scores that the write-ups mention. Open an issue if you want the originals.

**Benchmark names:** `test` is "General tasks" in the main README and `unseen` is "Held-out datasets". Since v3, two
of the five `unseen` datasets (sentiment and spam) are task types the model has trained on.
