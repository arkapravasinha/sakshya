"""Losses that respect per-question option groups."""

import numpy as np
import torch


def _per_question_logp(logits: torch.Tensor, option_qidx: torch.Tensor):
    """Yield (q, rows_with_q, mask, log-softmax within q) for each question index present."""
    for q in range(int(option_qidx.max().item()) + 1 if option_qidx.numel() else 0):
        m = option_qidx == q
        rows = m.any(-1)
        if not rows.any():
            continue
        masked = logits.masked_fill(~m, float("-inf"))[rows]
        yield q, rows, m[rows], torch.log_softmax(masked, dim=-1)


def target_ce(logits: torch.Tensor, targets: torch.Tensor, option_qidx: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against target distributions, softmax within each question; mean over real questions."""
    total, count = logits.new_zeros(()), 0
    for _, rows, m, logp in _per_question_logp(logits, option_qidx):
        t = targets[rows]
        per_row = -(t * logp.masked_fill(~m, 0.0)).sum(-1)
        total = total + per_row.sum()
        count += per_row.numel()
    if count == 0:
        return logits.sum() * 0.0 if logits.numel() else total
    return total / count


def per_question_probs(logits: torch.Tensor, option_qidx: torch.Tensor) -> list[list[np.ndarray]]:
    """Per row, per option-question (in question order): probability vector over that question's options."""
    out: list[list[np.ndarray]] = [[] for _ in range(logits.shape[0])]
    lg = logits.detach().float().cpu()
    qi = option_qidx.cpu()
    for b in range(lg.shape[0]):
        for q in range(int(qi[b].max().item()) + 1 if (qi[b] >= 0).any() else 0):
            m = qi[b] == q
            if m.any():
                out[b].append(torch.softmax(lg[b][m], -1).numpy())
    return out


def consistency_kl(logits: torch.Tensor, option_qidx: torch.Tensor, group_ids: list[str | None]) -> torch.Tensor:
    """Mean symmetric KL between same-group rows, per matching question (softmax within question); 0 if no pairs."""
    groups: dict[str, list[int]] = {}
    for i, g in enumerate(group_ids):
        if g is not None:
            groups.setdefault(g, []).append(i)
    terms = []
    for rows in groups.values():
        if len(rows) < 2:
            continue
        n_q = int(option_qidx[rows].max().item()) + 1
        for q in range(n_q):
            lps = [torch.log_softmax(logits[r][option_qidx[r] == q], -1) for r in rows if (option_qidx[r] == q).any()]
            for a in range(len(lps)):
                for b in range(a + 1, len(lps)):
                    la, lb = lps[a], lps[b]
                    if la.shape != lb.shape:
                        continue
                    pa, pb = la.exp(), lb.exp()
                    terms.append(0.5 * ((pa * (la - lb)).sum() + (pb * (lb - la)).sum()))
    if not terms:
        return logits.new_zeros(())
    return torch.stack(terms).mean()
