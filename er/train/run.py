"""CLI: train a model on processed JSONL splits.

uv run python -m er.train.run --model baseline --data data/processed --out checkpoints/baseline
"""

import argparse
from pathlib import Path

from transformers import AutoTokenizer

from er.data.mixture import load_jsonl
from er.model.backbone import Backbone
from er.train.loop import TrainConfig, train

MODELS = ("baseline", "race")


def build_model(name: str, config_override: dict | None = None, gradient_checkpointing: bool = False, **kw):
    backbone = Backbone(config_override=config_override, gradient_checkpointing=gradient_checkpointing)
    if name == "baseline":
        from er.model.baseline import SinglePassModel
        return SinglePassModel(backbone, beta=kw.get("beta", 0.5))
    if name == "race":
        from er.model.evidence_cell import EvidenceCell, EvidenceRaceModel
        n_heads = 16 if backbone.d % 16 == 0 and backbone.d >= 256 else 4
        return EvidenceRaceModel(backbone, EvidenceCell(backbone.d, n_heads=n_heads, n_mem=kw.pop("n_mem", 8)), **kw)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def model_kw_from_ckpt(ckpt: str | None) -> dict:
    """Architecture flags saved with a checkpoint (config.json "model_kw"); {} for older checkpoints."""
    if not ckpt:
        return {}
    import json
    f = Path(ckpt) / "config.json"
    return dict(json.loads(f.read_text()).get("model_kw") or {}) if f.exists() else {}


def run(argv=None, config_override: dict | None = None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--train", default="train", help="train file stem(s), comma separated")
    ap.add_argument("--val", default="val")
    ap.add_argument("--val_n", type=int, default=2000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--init_from", default=None)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--n_mem", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=0, help="LR warmup updates (from --start_step)")
    ap.add_argument("--lr_min_ratio", type=float, default=1.0, help="cosine-decay floor as a fraction of --lr")
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--start_step", type=int, default=0, help="with --init_from: resume this step's data position")
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--chunked", action="store_true", help="race: step t reads state chunk t (EvidenceRace v1.1)")
    ap.add_argument("--stable", action="store_true",
                    help="spike guard (skip grad-norm > 5x EMA) + rollback (loss EMA > 1.3x best -> reload, halve LR)")
    a = ap.parse_args(argv)

    data = Path(a.data)
    stems = a.train.split(",")
    train_ds = [e for s in stems for e in load_jsonl(data / f"{s}.jsonl")]
    val_ds = load_jsonl(data / f"{a.val}.jsonl")[: a.val_n]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    kw = {"beta": a.beta}
    model_kw = {}
    if a.model == "race":
        kw["n_mem"] = a.n_mem
        if a.chunked:
            model_kw["chunked"] = True
    kw.update(model_kw)
    model = build_model(a.model, config_override, gradient_checkpointing=True, **kw)
    cfg = TrainConfig(lr=a.lr, epochs=a.epochs, out_dir=a.out, dtype=a.dtype, device=a.device,
                      init_from=a.init_from, trained_on=stems, model_kw=model_kw, warmup_steps=a.warmup, lr_min_ratio=a.lr_min_ratio,
                      betas=(0.9, a.beta2), start_step=a.start_step, eval_every=a.eval_every, max_steps=a.max_steps,
                      **(dict(spike_factor=5.0, rollback_factor=1.3) if a.stable else {}))
    return train(model, cfg, train_ds, val_ds, tok)


if __name__ == "__main__":
    run()
