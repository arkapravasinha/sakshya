"""Uniform prediction record and the predictor for our own models."""

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from er.data.schema import DecisionExample


@dataclass
class Prediction:
    probs: dict[str, np.ndarray]           # qid -> probabilities over that question's options
    ms: float                              # wall-clock for the whole state
    input_tokens: int
    truncated: bool = False
    steps: dict[str, int] = field(default_factory=dict)
    escalate: dict[str, bool] = field(default_factory=dict)
    integers: dict[str, int] = field(default_factory=dict)


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def predict_baseline(model, ex: DecisionExample, tokenizer, max_len: int = 2048) -> Prediction:
    from er.model.losses import per_question_probs
    from er.train.collate import collate

    device = next(model.parameters()).device
    t0 = time.perf_counter()
    batch = collate([ex], tokenizer, max_len).to(device)
    logits, int_logits = model.outputs(batch)
    _sync(device)
    ms = (time.perf_counter() - t0) * 1000
    probs = per_question_probs(logits, batch.option_qidx)[0]
    qids = [q.qid for q in ex.questions if q.kind != "integer"]
    int_qids = [q.qid for q in ex.questions if q.kind == "integer"]
    ints = {} if int_logits is None else dict(zip(int_qids, int_logits.argmax(-1).tolist()))
    return Prediction(dict(zip(qids, probs)), ms, int(batch.attention_mask.sum()), integers=ints)
