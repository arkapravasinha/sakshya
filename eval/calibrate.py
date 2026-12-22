"""Pick b0 for a trained race model: the largest b0 whose `balanced` latency stays within the baseline's.

uv run python -m eval.calibrate --ckpt checkpoints/race --baseline_ms 38.5
"""

import argparse
import json
from pathlib import Path

from er.data.mixture import load_jsonl
from er.infer.decide import calibrate_b0


def _load(ckpt: str):
    from transformers import AutoTokenizer

    from er.device import pick_device
    from er.train.loop import load_checkpoint
    from er.train.run import build_model, model_kw_from_ckpt
    net = build_model("race", **model_kw_from_ckpt(ckpt))
    load_checkpoint(net, ckpt)
    return net.to(pick_device()).eval(), AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--baseline_ms", type=float, required=True, help="baseline median ms/state (eval/speed.py)")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--set", default="val")
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args(argv)
    net, tok = _load(a.ckpt)
    val = load_jsonl(Path(a.data) / f"{a.set}.jsonl")[: a.n]
    b0 = calibrate_b0(net, val, tok, baseline_ms_per_state=a.baseline_ms)
    (Path(a.ckpt) / "b0.json").write_text(json.dumps({"b0": b0, "baseline_ms": a.baseline_ms, "n": len(val)}))
    print(f"b0 = {b0}")


if __name__ == "__main__":
    main()
