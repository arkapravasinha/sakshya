"""One-shot evaluation: predict every example of a set, score it, write results/ JSON + a summary row.

uv run python -m eval.run_all --model baseline --ckpt checkpoints/baseline --set td_test
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from er.data.mixture import _family, load_jsonl
from er.eval.metrics import accuracy, brier, ece, escalate_precision, kl_from_gold, paraphrase_consistency

# Third-party numbers on typed-decisions test, as reported (not measured by us).
REPORTED = {
    "jev": {"accuracy": 0.727, "kl_from_gold": 1.442, "brier": 0.148, "ece": 0.144,
            "source": "LocalLLaMA/typed-decisions card, TypeSafe Jev 1.13.0, zero-shot"},
    "laya_zero_shot": {"accuracy": 0.362, "source": "convaiinnovations/laya README, base checkpoint"},
    "laya_finetuned": {"accuracy": 0.766, "source": "LocalLLaMA/typed-decisions card + Laya README"},
    "uniform": {"accuracy": 0.308, "kl_from_gold": 0.444, "brier": 0.238, "ece": 0.169,
                "source": "LocalLLaMA/typed-decisions card reference row"},
}
ABLATIONS = ("none", "no_loop", "no_mem", "raw_softmax", "no_consistency", "no_urgency")


def _gold(q) -> np.ndarray:
    if q.soft is not None:
        return np.array(q.soft, dtype=float)
    g = np.zeros(len(q.options))
    g[q.answer] = 1.0
    return g


def evaluate(examples, predict_fn) -> dict:
    preds_p, golds_p, correct, conf, pred_idx, groups = [], [], [], [], [], []
    fam_hits, src_hits = defaultdict(list), defaultdict(list)
    int_hits, ms, toks, trunc, steps, esc, esc_correct = [], [], [], [], [], [], []
    records = []
    for i, ex in enumerate(examples):
        p = predict_fn(ex)
        ms.append(p.ms)
        toks.append(p.input_tokens)
        trunc.append(p.truncated)
        for q in ex.questions:
            if q.kind == "integer":
                if q.qid in p.integers:
                    int_hits.append(p.integers[q.qid] == q.answer)
                continue
            pq, gq = np.asarray(p.probs[q.qid], dtype=float), _gold(q)
            ok = int(pq.argmax() == gq.argmax())
            preds_p.append(pq)
            golds_p.append(gq)
            correct.append(ok)
            conf.append(float(pq.max()))
            pred_idx.append(int(pq.argmax()))
            groups.append(f"{ex.group_id}/{q.qid}" if ex.group_id else None)
            fam_hits[_family(ex.source)].append(ok)
            src_hits[ex.source].append(ok)
            if q.qid in p.steps:
                steps.append(p.steps[q.qid])
            if q.qid in p.escalate:
                esc.append(p.escalate[q.qid])
                esc_correct.append(ok)
            records.append({"i": i, "qid": q.qid, "correct": ok, "confidence": float(pq.max()),
                            "escalate": p.escalate.get(q.qid), "steps": p.steps.get(q.qid)})
    nan = math.nan
    return {
        "n_examples": len(examples), "n_questions": len(correct), "_records": records,
        "accuracy": accuracy(np.array(pred_idx), np.array([g.argmax() for g in golds_p])) if correct else nan,
        "kl_from_gold": kl_from_gold(preds_p, golds_p), "brier": brier(preds_p, golds_p),
        "ece": ece(np.array(conf), np.array(correct)),
        "family_accuracy": {f: float(np.mean(v)) for f, v in sorted(fam_hits.items())},
        "anli_r3_accuracy": float(np.mean(src_hits["anli_r3"])) if src_hits.get("anli_r3") else nan,
        "paraphrase_consistency": paraphrase_consistency(np.array(pred_idx), groups),
        "counting_exact_match": float(np.mean(int_hits)) if int_hits else nan,
        "escalate_rate": float(np.mean(esc)) if esc else nan,
        "escalate_precision": escalate_precision(np.array(esc), np.array(esc_correct)) if esc else nan,
        "mean_steps": float(np.mean(steps)) if steps else nan,
        "median_ms": float(np.median(ms)) if ms else nan,
        "mean_input_tokens": float(np.mean(toks)) if toks else nan,
        "truncation_rate": float(np.mean(trunc)) if trunc else nan,
    }


def _laya_tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(hf_hub_download("convaiinnovations/laya", "tokenizer/tokenizer.json"))

    class _Wrap:
        def __call__(self, text, add_special_tokens=False):
            class R:
                input_ids = t.encode(text, add_special_tokens=add_special_tokens).ids
            return R()
    return _Wrap()


def resolve_b0(ckpt: str | None, b0: float | None) -> float:
    """--b0 flag, else the calibrated value in <ckpt>/b0.json, else 3.0."""
    if b0 is not None:
        return b0
    f = Path(ckpt) / "b0.json" if ckpt else None
    return json.loads(f.read_text())["b0"] if f and f.exists() else 3.0


def parse_urgency(urgency: str | None) -> str | float:
    if urgency is None:
        return "balanced"
    try:
        return float(urgency)
    except ValueError:
        return urgency


def conf_head_for(ckpt: str | None, ablation: str):
    """The trained confidence head in <ckpt>/conf_head.pt, unless the raw_softmax ablation is asked for."""
    f = Path(ckpt) / "conf_head.pt" if ckpt else None
    if ablation == "raw_softmax" or not (f and f.exists()):
        return None
    from er.model.confidence import load_head
    return load_head(f)


def load_for_ablation(net, ckpt: str, ablation: str) -> None:
    """Load a checkpoint; for no_mem (a lesion: memory slots removed from a model trained with them) drop the
    memory-slot tensor, whose shape no longer matches."""
    import torch
    from er.train.loop import load_checkpoint
    if ablation != "no_mem":
        load_checkpoint(net, ckpt)
        return
    state = torch.load(Path(ckpt) / "trainable.pt", map_location="cpu")
    net.load_state_dict({k: v for k, v in state.items() if k != "cell.mem"}, strict=False)


def result_name(model: str, track: str, ablation: str, urgency: str | None, tag: str | None = None) -> str:
    """Result file stem; a tag keeps a variant (e.g. the chunked race) from overwriting the plain model's files."""
    return f"{model}{'-' + tag if tag else ''}_{track}_{ablation}_{urgency or 'none'}"


def make_predictor(model: str, ckpt: str | None, urgency: str | None = None, ablation: str = "none",
                   b0: float | None = None):
    from transformers import AutoTokenizer

    if model == "zeroshot":
        from eval.zero_shot import load, predict
        lm, tok = load()
        return lambda ex: predict(ex, lm, tok)
    if model in ("laya", "laya_td"):
        from eval.laya_runner import load_engine, predict
        engine = load_engine("default" if model == "laya" else "typed-decisions")
        tok = _laya_tokenizer()
        return lambda ex: predict(ex, engine, tok, max_tokens=512 if model == "laya" else 1024)

    from er.device import pick_device
    from er.train import run as run_mod
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    kw = run_mod.model_kw_from_ckpt(ckpt) if model == "race" else {}
    net = run_mod.build_model(model, **kw, **({"n_mem": 0} if ablation == "no_mem" else {}))
    if ckpt:
        load_for_ablation(net, ckpt, ablation)
    net.to(pick_device()).eval()
    if model == "baseline":
        from er.eval.predict import predict_baseline
        return lambda ex: predict_baseline(net, ex, tok)
    from er.infer.decide import predict_race
    u, b, head = parse_urgency(urgency), resolve_b0(ckpt, b0), conf_head_for(ckpt, ablation)
    return lambda ex: predict_race(net, ex, tok, urgency=u, b0=b, ablation=ablation, conf_head=head)


def is_td_finetuned(trained_on: list[str]) -> bool:
    """True if any training file was the typed-decisions train split or an augmented copy of it."""
    return any(t == "td_train" or t.startswith("td_train_") for t in trained_on)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["baseline", "race", "zeroshot", "laya", "laya_td"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--set", default="td_test")
    ap.add_argument("--track", default="zeroshot", choices=["zeroshot", "finetuned"])
    ap.add_argument("--ablation", default="none")
    ap.add_argument("--urgency", default=None)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--b0", type=float, default=None)
    ap.add_argument("--tag", default=None, help="suffix on the model name in result files")
    a = ap.parse_args(argv)
    if a.ablation not in ABLATIONS:
        raise SystemExit(f"unknown ablation {a.ablation!r}; choose from {ABLATIONS}")
    if a.track == "finetuned" and a.model in ("baseline", "race"):
        cfg = Path(a.ckpt) / "config.json" if a.ckpt else None
        trained = json.loads(cfg.read_text()).get("trained_on", []) if cfg and cfg.exists() else []
        if not is_td_finetuned(trained):
            raise SystemExit("--track finetuned needs a checkpoint whose config.json trained_on includes td_train")

    import torch
    torch.manual_seed(a.seed)
    exs = load_jsonl(Path(a.data) / f"{a.set}.jsonl")[: a.limit]
    r = evaluate(exs, make_predictor(a.model, a.ckpt, a.urgency, a.ablation, a.b0))
    r.update(model=a.model, tag=a.tag, ckpt=a.ckpt, set=a.set, track=a.track, ablation=a.ablation, urgency=a.urgency,
             seed=a.seed)
    out = Path("results") / a.set / f"{result_name(a.model, a.track, a.ablation, a.urgency, a.tag)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    records = r.pop("_records")
    out.write_text(json.dumps(r, indent=2))
    out.with_suffix(".preds.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records))
    summary = Path("results/summary.md")
    if not summary.exists():
        summary.write_text("| set | model | track | ablation | urgency | acc | KL | Brier | ECE | ms | tokens |\n"
                           "|---|---|---|---|---|---|---|---|---|---|---|\n")
    with summary.open("a") as f:
        f.write(f"| {a.set} | {a.model}{'-' + a.tag if a.tag else ''} | {a.track} | {a.ablation} | {a.urgency or '-'} | {r['accuracy']:.4f} | "
                f"{r['kl_from_gold']:.4f} | {r['brier']:.4f} | {r['ece']:.4f} | {r['median_ms']:.1f} | "
                f"{r['mean_input_tokens']:.0f} |\n")
    print(json.dumps({k: v for k, v in r.items() if k != "family_accuracy"}, indent=2))


if __name__ == "__main__":
    main()
