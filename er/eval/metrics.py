"""Metrics. accuracy, kl_from_gold, brier and ece follow the typed-decisions card's official scorer
(LocalLLaMA/typed-decisions, bench/score_with_jobs.py):

- accuracy: argmax(pred) == argmax(gold), averaged over questions.
- kl_from_gold: sum_i g_i * log(g_i / max(p_i, 1e-9)) over g_i > 0, averaged over questions.
- brier: sum_i (p_i - g_i)^2 (multi-class sum), averaged over questions.
- ece: 10 equal-width bins on max(p); sum_b n_b/n * |acc_b - conf_b|.
"""

import math

import numpy as np


def accuracy(pred: np.ndarray, gold: np.ndarray) -> float:
    pred, gold = np.asarray(pred), np.asarray(gold)
    return float((pred == gold).mean()) if len(pred) else math.nan


def kl_from_gold(pred_probs: list[np.ndarray], gold_probs: list[np.ndarray]) -> float:
    vals = [sum(g * math.log(g / max(p, 1e-9)) for g, p in zip(gq, pq) if g > 0)
            for pq, gq in zip(pred_probs, gold_probs)]
    return float(np.mean(vals)) if vals else math.nan


def brier(pred_probs: list[np.ndarray], gold_probs: list[np.ndarray]) -> float:
    vals = [float(((np.asarray(p) - np.asarray(g)) ** 2).sum()) for p, g in zip(pred_probs, gold_probs)]
    return float(np.mean(vals)) if vals else math.nan


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    n = len(conf)
    if n == 0:
        return math.nan
    total = 0.0
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def paraphrase_consistency(pred: np.ndarray, group_ids: list[str | None]) -> float:
    groups: dict[str, set] = {}
    counts: dict[str, int] = {}
    for p, g in zip(pred, group_ids):
        if g is None:
            continue
        groups.setdefault(g, set()).add(int(p))
        counts[g] = counts.get(g, 0) + 1
    real = [g for g in groups if counts[g] >= 2]
    return float(np.mean([len(groups[g]) == 1 for g in real])) if real else math.nan


def escalate_precision(escalate: np.ndarray, correct: np.ndarray) -> float:
    escalate, correct = np.asarray(escalate, bool), np.asarray(correct)
    if not escalate.any():
        return math.nan
    return float((correct[escalate] == 0).mean())


def definition_follow_rate(pred_idx: np.ndarray, gold_idx_after_swap: np.ndarray) -> float:
    """On definition-swapped sets gold moves with the definition, so this is accuracy there."""
    return accuracy(pred_idx, gold_idx_after_swap)
