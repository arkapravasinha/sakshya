"""Turn a training checkpoint into a release folder: safetensors weights and a config with no local paths.

    uv run python -m sakshya.release checkpoints/race_v2 release/sakshya-0.6b --name sakshya-0.6b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

BASE_MODEL = "Qwen/Qwen3-0.6B"


def export(ckpt: str | Path, out: str | Path, name: str) -> Path:
    ckpt, out = Path(ckpt), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(ckpt / "trainable.pt", map_location="cpu")
    save_file({k: v.contiguous() for k, v in state.items()}, out / "model.safetensors")
    train_cfg = json.loads((ckpt / "config.json").read_text())
    b0f = ckpt / "b0.json"
    cfg = {"name": name, "base_model": BASE_MODEL, "model_kw": train_cfg.get("model_kw", {}),
           "b0": json.loads(b0f.read_text())["b0"] if b0f.exists() else 3.0, "t_max": 8, "max_len": 2048}
    head = ckpt / "conf_head.pt"
    if head.exists():
        d = torch.load(head, map_location="cpu")
        save_file({k: v.contiguous() for k, v in d["state"].items()}, out / "conf_head.safetensors")
        cfg["conf_head"] = {"n_features": d["n_features"], "hidden": d["hidden"]}
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return out


def read_state(path: str | Path) -> tuple[dict, dict]:
    path = Path(path)
    return load_file(path / "model.safetensors"), json.loads((path / "config.json").read_text())


def read_conf_head(path: str | Path):
    from er.model.confidence import ConfidenceHead

    path = Path(path)
    c = json.loads((path / "config.json").read_text())["conf_head"]
    head = ConfidenceHead(c["n_features"], c["hidden"])
    head.load_state_dict(load_file(path / "conf_head.safetensors"))
    return head.eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--name", required=True)
    a = ap.parse_args(argv)
    print(export(a.ckpt, a.out, a.name))


if __name__ == "__main__":
    main()
