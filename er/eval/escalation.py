"""Matched-escalation comparison: does the race escalate better than confidence thresholding at the same rate?"""

import math

import numpy as np


def match_threshold(conf: np.ndarray, rate: float) -> np.ndarray:
    """Escalate the round(rate * n) lowest-confidence items (stable on ties)."""
    conf = np.asarray(conf, float)
    k = int(round(rate * len(conf)))
    esc = np.zeros(len(conf), bool)
    esc[np.argsort(conf, kind="stable")[:k]] = True
    return esc


def selective_metrics(correct, escalate) -> dict:
    correct, escalate = np.asarray(correct, float), np.asarray(escalate, bool)
    auto = ~escalate
    return {
        "escalate_rate": float(escalate.mean()) if len(escalate) else math.nan,
        "automated_error": float(1 - correct[auto].mean()) if auto.any() else math.nan,
        "automated_accuracy": float(correct[auto].mean()) if auto.any() else math.nan,
        "escalate_precision": float(1 - correct[escalate].mean()) if escalate.any() else math.nan,
    }


def aurc(correct, conf) -> float:
    """Area under the risk-coverage curve: mean selective error over coverages 1/n..n/n (lower is better)."""
    correct = np.asarray(correct, float)
    order = np.argsort(-np.asarray(conf, float), kind="stable")
    errs = np.cumsum(1 - correct[order])
    return float(np.mean(errs / np.arange(1, len(correct) + 1)))


def paired_bootstrap(a, b, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of per-item differences a - b with a 95% percentile bootstrap interval."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _boot_diff(fn, n: int = 2000, seed: int = 0, size: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    full = fn(np.arange(size))
    vals = [fn(rng.integers(0, size, size)) for _ in range(n)]
    vals = np.array([v for v in vals if not math.isnan(v)])
    if not len(vals):
        return full, math.nan, math.nan
    return full, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def compare(race_preds: list[dict], ref_preds: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Race escalates on its own; the reference escalates its lowest-confidence items at the race's rate."""
    race = {(r["i"], r["qid"]): r for r in race_preds}
    ref = {(r["i"], r["qid"]): r for r in ref_preds}
    if set(race) != set(ref):
        raise ValueError(f"item sets differ: {len(set(race) ^ set(ref))} items not in both")
    keys = sorted(race)
    rc = np.array([race[k]["correct"] for k in keys], float)
    re_ = np.array([bool(race[k]["escalate"]) for k in keys])
    rconf = np.array([race[k]["confidence"] for k in keys], float)
    fc = np.array([ref[k]["correct"] for k in keys], float)
    fconf = np.array([ref[k]["confidence"] for k in keys], float)
    fe = match_threshold(fconf, re_.mean())

    def diff(metric):
        return lambda idx: selective_metrics(rc[idx], re_[idx])[metric] - selective_metrics(fc[idx], fe[idx])[metric]

    return {
        "n": len(keys),
        "race": selective_metrics(rc, re_), "ref": selective_metrics(fc, fe),
        "aurc": {"race": aurc(rc, rconf), "ref": aurc(fc, fconf)},
        "automated_error_diff": _boot_diff(diff("automated_error"), n_boot, seed, len(keys)),
        "escalate_precision_diff": _boot_diff(diff("escalate_precision"), n_boot, seed, len(keys)),
    }


def rate_curve(correct, conf, rates=np.arange(0.05, 0.41, 0.05)) -> list[tuple[float, float]]:
    """Automated error at each escalation rate when escalating the lowest-confidence items."""
    return [(float(r), selective_metrics(correct, match_threshold(conf, r))["automated_error"]) for r in rates]
