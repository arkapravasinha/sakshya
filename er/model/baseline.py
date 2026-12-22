"""Single-pass "System 1" baseline: one backbone pass, one linear score per option."""

import torch
from torch import nn

from er.model.backbone import Backbone, pool_options
from er.model.losses import consistency_kl, target_ce
from er.model.number_head import NumberHead, gather_positions, integer_slots, soft_ce
from er.train.collate import Batch


class SinglePassModel(nn.Module):
    def __init__(self, backbone: Backbone, beta: float = 0.5):
        super().__init__()
        self.backbone, self.beta = backbone, beta
        self.score = nn.Linear(backbone.d, 1)
        self.number = NumberHead(backbone.d)

    def outputs(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Option logits (B, N_max) and integer logits (M, max_n+1) for the batch's M integer questions."""
        H = self.backbone(batch.input_ids, batch.attention_mask)
        O, _ = pool_options(H, batch.option_spans)
        logits = self.score(O.float()).squeeze(-1).masked_fill(batch.option_qidx < 0, float("-inf"))
        rows, _, pos, _ = integer_slots(batch)
        return logits, (self.number(gather_positions(H, rows, pos)) if rows else None)

    def forward(self, batch: Batch) -> torch.Tensor:
        return self.outputs(batch)[0]

    def loss(self, batch: Batch) -> torch.Tensor:
        logits, int_logits = self.outputs(batch)
        loss = target_ce(logits, batch.targets, batch.option_qidx)
        if int_logits is not None:
            loss = loss + soft_ce(int_logits, integer_slots(batch)[3])
        if self.beta:
            loss = loss + self.beta * consistency_kl(logits, batch.option_qidx, batch.group_ids)
        return loss
