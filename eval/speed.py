"""Latency and token-cost benchmark: batch 1, warm-up, then median / p90 ms per state."""

import argparse
import json
from pathlib import Path

import time

import numpy as np


def measure(predict_fn, examples, warmup: int = 10, runs: int = 100) -> dict:
    for ex in examples[:warmup]:
        predict_fn(ex)
    ms, toks, trunc = [], [], []
    for ex in examples[:runs]:
        t0 = time.perf_counter()
        p = predict_fn(ex)
        ms.append((time.perf_counter() - t0) * 1000)
        toks.append(p.input_tokens)
        trunc.append(p.truncated)
    return {"median_ms": float(np.median(ms)), "p90_ms": float(np.percentile(ms, 90)),
            "mean_input_tokens": float(np.mean(toks)), "truncation_rate": float(np.mean(trunc)), "n": len(ms)}


def main(argv=None):
    from eval.run_all import make_predictor
    from er.data.mixture import load_jsonl

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--set", default="td_test")
    ap.add_argument("--urgency", default=None)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--b0", type=float, default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args(argv)
    exs = load_jsonl(Path(a.data) / f"{a.set}.jsonl")
    fn = make_predictor(a.model, a.ckpt, a.urgency, b0=a.b0)
    r = measure(fn, exs)
    out = Path("results") / f"speed_{a.model}{'-' + a.tag if a.tag else ''}_{a.urgency or 'none'}_{a.set}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
