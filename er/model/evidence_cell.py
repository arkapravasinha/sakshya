"""Evidence Cell: a small weight-shared loop that accumulates evidence per option (a "race" of accumulators).

The backbone runs once; the cell then iterates T steps over a slot state
[N_max option slots | n_mem memory slots | 1 state slot], reading the backbone states through cross-attention
and emitting an evidence increment per option each step. Accumulators A_t = sum_{s<=t} e_s.
"""

from dataclasses import dataclass

import torch
from torch import nn

from er.model.backbone import Backbone, pool_options
from er.model.chunks import chunk_masks
from er.model.losses import consistency_kl, target_ce
from er.model.number_head import NumberHead, gather_positions, integer_slots, soft_ce
from er.train.collate import Batch


class _CellLayer(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, H, self_pad, H_pad):
        h = self.ln1(x)
        x = x + self.self_attn(h, h, h, key_padding_mask=self_pad, need_weights=False)[0]
        h = self.ln2(x)
        x = x + self.cross_attn(h, H, H, key_padding_mask=H_pad, need_weights=False)[0]
        return x + self.mlp(self.ln3(x))


class EvidenceCell(nn.Module):
    def __init__(self, d: int, n_layers: int = 2, n_heads: int = 16, n_mem: int = 8, max_questions: int = 16):
        super().__init__()
        self.d, self.n_mem = d, n_mem
        self.q_emb = nn.Embedding(max_questions, d)
        self.mem = nn.Parameter(torch.randn(n_mem, d) * 0.02)
        self.state_slot = nn.Parameter(torch.randn(1, d) * 0.02)
        self.layers = nn.ModuleList(_CellLayer(d, n_heads) for _ in range(n_layers))
        self.ln_out = nn.LayerNorm(d)
        self.evidence = nn.Linear(d, 1)

    def init_state(self, O: torch.Tensor, option_qidx: torch.Tensor) -> torch.Tensor:
        """O: (B, N_max, d) pooled option spans -> state (B, N_max + n_mem + 1, d)."""
        B = O.shape[0]
        opt_mask = (option_qidx >= 0).unsqueeze(-1)
        opts = (O + self.q_emb(option_qidx.clamp(min=0))) * opt_mask
        rest = torch.cat([self.mem, self.state_slot], 0).unsqueeze(0).expand(B, -1, -1)
        return torch.cat([opts, rest.to(opts.dtype)], 1)

    def step(self, state, H, H_mask, opt_mask):
        B, N = opt_mask.shape
        self_pad = torch.cat([~opt_mask, opt_mask.new_zeros(B, self.n_mem + 1)], 1)
        H = H.to(state.dtype)
        for layer in self.layers:
            state = layer(state, H, self_pad, ~H_mask.bool())
        e = self.evidence(self.ln_out(state[:, :N])).squeeze(-1)
        return state, e.masked_fill(~opt_mask, 0.0)


@dataclass
class RaceOutput:
    A: torch.Tensor            # (T, B, N_max) accumulators, -inf on padding
    e: torch.Tensor            # (T, B, N_max) evidence increments, 0 on padding
    opt_mask: torch.Tensor     # (B, N_max)
    option_qidx: torch.Tensor  # (B, N_max)
    pooled: torch.Tensor       # (B, d) mean of backbone states
    int_logits: torch.Tensor | None = None  # (T, M, max_n+1) for the batch's M integer questions


class EvidenceRaceModel(nn.Module):
    def __init__(self, backbone: Backbone, cell: EvidenceCell, t_max: int = 8, lam: float = 0.01,
                 commit_margin: float = 2.0, beta: float = 0.5, chunked: bool = False):
        super().__init__()
        self.backbone, self.cell = backbone, cell
        self.t_max, self.lam, self.commit_margin, self.beta = t_max, lam, commit_margin, beta
        self.chunked = chunked
        d = cell.d
        self.num_proj = nn.Linear(d, d)
        self.number = NumberHead(d)

    def int_inputs(self, batch: Batch, H: torch.Tensor):
        """(rows, projected hidden state at each integer question's answer position) or None."""
        rows, _, pos, _ = integer_slots(batch)
        if not rows:
            return None
        return torch.tensor(rows, device=H.device), self.num_proj(gather_positions(H, rows, pos))

    def int_step(self, state: torch.Tensor, n_opt: int, inp) -> torch.Tensor:
        """Integer logits from the memory + state slots (number sense lives in working memory)."""
        rows, hn = inp
        return self.number(state[:, n_opt:].mean(1)[rows] + hn)

    def race_inputs(self, batch: Batch, H: torch.Tensor):
        """(option vectors for the initial slots, per-step reading masks or None).

        Unchunked: options pool the answer-list spans (which have read the whole state); every step reads all of H.
        Chunked: options pool their question-block lines (written before the state, so they have not read it under
        the causal backbone), and step t reads the question block plus state chunk t (the last chunk repeats)."""
        if not self.chunked:
            return pool_options(H, batch.option_spans)[0], None
        O = pool_options(H, batch.prefix_option_spans)[0]
        return O, chunk_masks(batch.attention_mask, batch.prefix_len, batch.state_range, self.t_max)

    def step_mask(self, batch: Batch, masks, t: int):
        """Reading mask for step t (0-based)."""
        return batch.attention_mask if masks is None else masks[min(t, masks.shape[0] - 1)]

    def forward(self, batch: Batch, t_max: int | None = None) -> RaceOutput:
        T = t_max or self.t_max
        H = self.backbone(batch.input_ids, batch.attention_mask)
        O, masks = self.race_inputs(batch, H)
        H, O = H.float(), O.float()
        am = batch.attention_mask.unsqueeze(-1).to(H.dtype)
        pooled = (H * am).sum(1) / am.sum(1).clamp(min=1)
        opt_mask = batch.option_qidx >= 0
        state = self.cell.init_state(O, batch.option_qidx)
        inp = self.int_inputs(batch, H)
        es, ints = [], []
        for t in range(T):
            state, e = self.cell.step(state, H, self.step_mask(batch, masks, t), opt_mask)
            es.append(e)
            if inp is not None:
                ints.append(self.int_step(state, opt_mask.shape[1], inp))
        e = torch.stack(es)
        A = e.cumsum(0).masked_fill(~opt_mask, float("-inf"))
        return RaceOutput(A, e, opt_mask, batch.option_qidx, pooled, torch.stack(ints) if ints else None)

    def _commit_penalty(self, out: RaceOutput, targets: torch.Tensor) -> torch.Tensor:
        """Mean over (t>=2, row, question) already right with margin >= commit_margin at t-1 of sum |e_t| in q."""
        vals = []
        qidx = out.option_qidx
        for q in range(int(qidx.max().item()) + 1 if qidx.numel() else 0):
            m = qidx == q
            rows = m.sum(-1) >= 2
            if not rows.any():
                continue
            gold = targets.masked_fill(~m, -1.0).argmax(-1)
            for t in range(1, out.A.shape[0]):
                prev = out.A[t - 1].detach().masked_fill(~m, float("-inf"))
                top = prev.topk(2, dim=-1)
                ok = rows & (top.indices[:, 0] == gold) & ((top.values[:, 0] - top.values[:, 1]) >= self.commit_margin)
                if ok.any():
                    vals.append((out.e[t].abs() * m)[ok].sum(-1))
        if not vals:
            return out.e.sum() * 0.0
        return torch.cat(vals).mean()

    def loss(self, batch: Batch) -> torch.Tensor:
        out = self(batch, self.t_max)
        T = out.A.shape[0]
        Z = T * (T + 1) / 2
        l_ce = sum((t + 1) / Z * target_ce(out.A[t], batch.targets, batch.option_qidx) for t in range(T))
        if out.int_logits is not None:
            ns = integer_slots(batch)[3]
            l_ce = l_ce + sum((t + 1) / Z * soft_ce(out.int_logits[t], ns) for t in range(T))
        commit = self._commit_penalty(out, batch.targets)
        loss = l_ce + self.lam * commit
        kl = consistency_kl(out.A[-1], batch.option_qidx, batch.group_ids) if self.beta else l_ce.new_zeros(())
        if self.beta:
            loss = loss + self.beta * kl
        # Unweighted per-term values of the last call, for logging (the loss = ce + lam*commit + beta*kl).
        self.last_parts = {"ce": float(l_ce.detach()), "commit": float(commit.detach()), "kl": float(kl.detach()),
                           "final_absA": float(out.A[-1][out.opt_mask].detach().abs().mean())
                           if out.opt_mask.any() else 0.0}
        return loss
