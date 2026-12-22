# Scripts

The released models were trained in stages, each continuing from the last. Run from the repo root.

| Step | Command | Produces |
|---|---|---|
| 1 | `uv run python -m er.data.mixture` | `data/processed` |
| 2 | `uv run python -m er.train.run --model race --out checkpoints/race_v2 --lr 1e-4 --warmup 200 --lr_min_ratio 0.1 --beta2 0.95 --stable` | v2 |
| 3 | `uv run python scripts/build_td_aug.py` | augmented typed-decisions data |
| 4 | `uv run python scripts/build_mix_v3.py`, then `bash scripts/pipeline_v3.sh` | v3 |
| 5 | `uv run python scripts/build_mix_v4.py`, then `bash scripts/pipeline_v4.sh` | v4 and v4-td (released) |
| 6 | `uv run python -m sakshya.release checkpoints/race_v4 release/sakshya-0.6b --name sakshya-0.6b` | release folder |

The original v2 run was resumed from a 2,000-step checkpoint, so step 2 will not reproduce it exactly.

Step 3 needs `data/td_ft/td_train.jsonl` and `td_val.jsonl`, the typed-decisions training split. The repo does not
yet have a script that builds them.

- `finetune_td_v2.sh`: the first definition-swap fine-tune ([results](../results/fix_a.md)).
- `diag/`: diagnostics used in the research notes.
- `archive/`: one-off pipelines from earlier experiments, kept for reference.
