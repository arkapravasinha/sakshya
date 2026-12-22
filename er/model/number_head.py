"""Number sense: a population of log-Gaussian tuned units over integers 0..max_n (Weber-like scaling).

Unit j prefers value c_j (log-spaced); its tuning curve over integer k is Gaussian in log(k+1).
The head maps a vector to a distribution over units, mixes their tuning curves, and adds a learned readout.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def _logk(max_n: int) -> torch.Tensor:
    return torch.log(torch.arange(max_n + 1, dtype=torch.float32) + 1)


def soft_target(n: int, max_n: int = 1000, sigma: float = 0.15) -> torch.Tensor:
    """Gaussian in log(k+1) space centred on log(n+1); sums to 1."""
    w = torch.exp(-((_logk(max_n) - math.log(n + 1)) ** 2) / (2 * sigma ** 2))
    return w / w.sum()


def soft_ce(logits: torch.Tensor, ns: list[int], max_n: int = 1000) -> torch.Tensor:
    """Mean cross-entropy of (M, max_n+1) integer logits against soft targets for counts ns."""
    tgt = torch.stack([soft_target(min(max(n, 0), max_n), max_n) for n in ns]).to(logits.device)
    return -(tgt * logits.float().log_softmax(-1)).sum(-1).mean()


class NumberHead(nn.Module):
    def __init__(self, d: int, max_n: int = 1000, n_units: int = 64, width: float = 0.25):
        super().__init__()
        self.max_n = max_n
        centres = torch.linspace(0, math.log(max_n + 1), n_units)
        tuning = torch.exp(-((_logk(max_n)[None] - centres[:, None]) ** 2) / (2 * width ** 2))
        self.register_buffer("tuning", tuning / tuning.sum(-1, keepdim=True), persistent=False)
        self.units = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_units))
        self.readout = nn.Linear(n_units, max_n + 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        u = self.units(v.float())
        mix = u.softmax(-1) @ self.tuning
        return torch.log(mix + 1e-6) + self.readout(u)


def integer_slots(batch) -> tuple[list[int], list[int], list[int], list[int]]:
    """(row, question index, token position, answer) for every integer question in the batch."""
    rows, qis, pos, ns = [], [], [], []
    for b, row in enumerate(batch.number_pos):
        for qi, p in enumerate(row):
            if p is not None:
                rows.append(b), qis.append(qi), pos.append(p), ns.append(batch.int_answers[b][qi])
    return rows, qis, pos, ns


def gather_positions(H: torch.Tensor, rows: list[int], pos: list[int]) -> torch.Tensor:
    return H[torch.tensor(rows, device=H.device), torch.tensor(pos, device=H.device)]
