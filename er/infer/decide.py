"""Threshold inference: run the evidence race step by step and stop each question when its lead is big enough.

The stopping bound shrinks with time, B(t) = b0 * (1 - u)^t, where u is the urgency. A question that never
reaches the bound by t_cap is unresolved; it escalates when its conflict score exceeds escalate_tau.
"""

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from er.data.schema import DecisionExample
from er.eval.predict import Prediction, _sync
from er.train.collate import collate

URGENCY = {"careful": 0.0, "balanced": 0.15, "fast": 0.4}


@dataclass
class Decision:
    qid: str
    answer: int
    probabilities: list[float]
    probability: float
    steps: int
    escalate: bool
    conflict: float
    expected_level: float | None


def threshold(t: int, b0: float, u: float) -> float:
    return b0 * (1 - u) ** t


def _urgency(urgency: str | float) -> float:
    if isinstance(urgency, str):
        if urgency not in URGENCY:
            raise ValueError(f"unknown urgency {urgency!r}; choose from {sorted(URGENCY)} or a float in [0, 1)")
        return URGENCY[urgency]
    u = float(urgency)
    if not 0.0 <= u < 1.0:
        raise ValueError(f"urgency must be in [0, 1), got {u}")
    return u


def _margin(a: torch.Tensor) -> float:
    if a.numel() < 2:
        return math.inf
    top = a.topk(2).values
    return float(top[0] - top[1])


def conflict_score(A_q: torch.Tensor, b0: float) -> float:
    a = A_q[torch.isfinite(A_q)].float()
    n = a.numel()
    if n <= 1:
        return 0.0
    p = a.softmax(-1)
    ent = float(-(p * p.clamp_min(1e-12).log()).sum())
    return 0.5 * (1 - min(_margin(a) / b0, 1.0)) + 0.5 * ent / math.log(n)


@dataclass
class RaceRecord:
    scores: torch.Tensor   # accumulators (options) or logits (integer) at the stop step
    steps: int
    resolved: bool
    is_int: bool
    traj: torch.Tensor     # (steps, n) scores at each step up to the stop


INT_TOLERANCE = 0.3  # 2 sigma of the number head's soft target, in log(k+1) units


def _int_margin(logits: torch.Tensor) -> float:
    """Top-1 logit minus the best logit outside the top's tolerance window (neighbouring counts don't compete)."""
    logk = torch.log(torch.arange(logits.numel(), device=logits.device, dtype=torch.float32) + 1)
    top = int(logits.argmax())
    out = (logk - logk[top]).abs() > INT_TOLERANCE
    return float(logits[top] - logits[out].max()) if out.any() else math.inf


def _int_conflict(logits: torch.Tensor, b0: float) -> float:
    p = logits.float().softmax(-1)
    ent = float(-(p * p.clamp_min(1e-12).log()).sum())
    return 0.5 * (1 - min(_int_margin(logits) / b0, 1.0)) + 0.5 * ent / math.log(logits.numel())


@torch.no_grad()
def _race(model, batch, u: float, b0: float, t_cap: int):
    """Per row: {question index: RaceRecord}, plus the pooled backbone state per row."""
    from er.model.number_head import integer_slots

    H = model.backbone(batch.input_ids, batch.attention_mask)
    O, masks = model.race_inputs(batch, H)
    H, O = H.float(), O.float()
    qidx = batch.option_qidx
    opt_mask = qidx >= 0
    state = model.cell.init_state(O, qidx)
    inp = model.int_inputs(batch, H)
    int_rows, int_qis, _, _ = integer_slots(batch)
    B = qidx.shape[0]
    questions = [sorted({int(q) for q in qidx[b][qidx[b] >= 0].tolist()}) for b in range(B)]
    n_q = [len(questions[b]) + int_rows.count(b) for b in range(B)]
    am = batch.attention_mask.unsqueeze(-1).to(H.dtype)
    pooled = (H * am).sum(1) / am.sum(1).clamp(min=1)
    A = torch.zeros(qidx.shape, device=qidx.device)
    frozen = torch.zeros_like(opt_mask)
    done: list[dict[int, RaceRecord]] = [{} for _ in range(B)]
    hist: list[dict[int, list]] = [{} for _ in range(B)]

    def record(b, q, a, t, resolved, is_int):
        hist[b].setdefault(q, []).append(a.clone())
        if resolved or t == t_cap:
            done[b][q] = RaceRecord(a.clone(), t, resolved, is_int, torch.stack(hist[b][q]))
    for t in range(1, t_cap + 1):
        state, e = model.cell.step(state, H, model.step_mask(batch, masks, t - 1), opt_mask)
        A = A + e.float().masked_fill(frozen, 0.0)
        bound = threshold(t, b0, u)
        for b in range(B):
            for q in questions[b]:
                if q in done[b]:
                    continue
                m = qidx[b] == q
                a = A[b][m]
                ok = _margin(a) >= bound
                record(b, q, a, t, ok, False)
                if ok:
                    frozen[b] |= m
        if inp is not None:
            il = model.int_step(state, qidx.shape[1], inp).float()
            for i, (b, q) in enumerate(zip(int_rows, int_qis)):
                if q in done[b]:
                    continue
                record(b, q, il[i], t, _int_margin(il[i]) >= bound, True)
        if all(len(done[b]) == n_q[b] for b in range(B)):
            break
    return done, pooled


def _recalibrate(p: torch.Tensor, r: RaceRecord, pooled, kind: str, conf_head) -> torch.Tensor:
    """Set the chosen option's probability to the head's confidence; share the rest in proportion."""
    from er.model.confidence import trajectory_features
    with torch.no_grad():
        c = float(conf_head(trajectory_features(r.traj, r.steps, pooled, kind)[None])[0])
    k, n = int(p.argmax()), len(p)
    c = max(c, 1.0 / n + 1e-4)  # the head rescales confidence; it never changes the chosen option
    rest = p.clone()
    rest[k] = 0.0
    z = float(rest.sum())
    rest = rest / z * (1 - c) if z > 0 else torch.full_like(p, (1 - c) / max(n - 1, 1))
    if n > 1 and float(rest.max()) >= c:  # proportional share would outrank the choice: spread evenly
        rest = torch.full_like(p, (1 - c) / (n - 1))
    rest[k] = c
    return rest


def _decisions(ex: DecisionExample, row: dict, pooled: torch.Tensor, b0: float, escalate_tau: float,
               conf_head=None) -> list[Decision]:
    out = []
    for q, r in sorted(row.items()):
        a, steps, resolved, is_int = r.scores, r.steps, r.resolved, r.is_int
        qq = ex.questions[q]
        p = a.float().softmax(-1).cpu()
        if is_int:
            conflict = _int_conflict(a, b0)
            out.append(Decision(qq.qid, int(p.argmax()), [], float(p.max()), steps,
                                (not resolved) and conflict > escalate_tau, conflict, None))
            continue
        conflict = conflict_score(a, b0)
        level = float((p * torch.arange(len(p))).sum()) if qq.kind == "score" else None
        if conf_head is not None:
            p = _recalibrate(p, r, pooled, qq.kind, conf_head)
        out.append(Decision(qq.qid, int(p.argmax()), p.tolist(), float(p.max()), steps,
                            (not resolved) and conflict > escalate_tau, conflict, level))
    return out


def race_trajectories(model, examples: list[DecisionExample], tokenizer, urgency: str | float = "balanced",
                      b0: float = 3.0, t_cap: int = 8, max_len: int = 2048):
    """[(row records, pooled state)] per example."""
    u = _urgency(urgency)
    device = next(model.parameters()).device
    batch = collate(examples, tokenizer, max_len).to(device)
    rows, pooled = _race(model, batch, u, b0, t_cap)
    return [(row, pooled[b].cpu()) for b, row in enumerate(rows)]


def decide_batch(model, examples: list[DecisionExample], tokenizer, urgency: str | float = "balanced",
                 b0: float = 3.0, t_cap: int = 8, escalate_tau: float = 0.5, max_len: int = 2048,
                 conf_head=None) -> list[list[Decision]]:
    runs = race_trajectories(model, examples, tokenizer, urgency, b0, t_cap, max_len)
    return [_decisions(ex, row, pooled, b0, escalate_tau, conf_head) for ex, (row, pooled) in zip(examples, runs)]


def decide(model, ex: DecisionExample, tokenizer, urgency: str | float = "balanced", b0: float = 3.0,
           t_cap: int = 8, escalate_tau: float = 0.5, conf_head=None) -> list[Decision]:
    return decide_batch(model, [ex], tokenizer, urgency, b0, t_cap, escalate_tau, conf_head=conf_head)[0]


def calibrate_b0(model, val: list[DecisionExample], tokenizer, baseline_ms_per_state: float,
                 grid=np.linspace(0.5, 8, 16)) -> float:
    """Largest b0 whose `balanced` median latency per state is <= the baseline's; the smallest b0 if none is."""
    grid = sorted(float(g) for g in grid)
    best = grid[0]
    for b0 in grid:
        ms = []
        for ex in val:
            t0 = time.perf_counter()
            decide(model, ex, tokenizer, "balanced", b0=b0)
            ms.append((time.perf_counter() - t0) * 1000)
        if float(np.median(ms)) <= baseline_ms_per_state:
            best = b0
    return best


def predict_race(model, ex: DecisionExample, tokenizer, urgency: str | float = "balanced", b0: float = 3.0,
                 t_cap: int = 8, escalate_tau: float = 0.5, ablation: str = "none", conf_head=None) -> Prediction:
    if ablation == "no_loop":
        t_cap = 1
    if ablation == "no_urgency":
        urgency = 0.0
    if ablation == "raw_softmax":
        conf_head = None
    device = next(model.parameters()).device
    t0 = time.perf_counter()
    ds = decide(model, ex, tokenizer, urgency, b0, t_cap, escalate_tau, conf_head)
    _sync(device)
    ms = (time.perf_counter() - t0) * 1000
    n_tok = int(collate([ex], tokenizer).attention_mask.sum())
    kinds = {q.qid: q.kind for q in ex.questions}
    return Prediction({d.qid: np.array(d.probabilities) for d in ds if kinds[d.qid] != "integer"}, ms, n_tok,
                      steps={d.qid: d.steps for d in ds}, escalate={d.qid: d.escalate for d in ds},
                      integers={d.qid: d.answer for d in ds if kinds[d.qid] == "integer"})
