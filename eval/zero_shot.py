"""Zero-shot baseline: a causal LM scores each option name by log-probability after the prompt."""

import time

import numpy as np
import torch

from er.data.schema import DecisionExample
from er.eval.predict import Prediction

MODEL_ID = "Qwen/Qwen3-1.7B"


def _prompt(ex: DecisionExample, q) -> str:
    lines = [f"State:\n{ex.state}\n", f"Question: {q.instructions}", "Options:"]
    for k, name in enumerate(q.options):
        d = f": {q.definitions[k]}" if q.definitions else ""
        lines.append(f"- {name}{d}")
    lines.append("Answer with one option name.\nAnswer:")
    return "\n".join(lines)


@torch.no_grad()
def predict(ex: DecisionExample, model, tokenizer, max_len: int = 4096) -> Prediction:
    device = next(model.parameters()).device
    t0 = time.perf_counter()
    probs, n_in = {}, 0
    for q in ex.questions:
        if q.kind == "integer":
            continue
        prompt_ids = tokenizer(_prompt(ex, q), add_special_tokens=False).input_ids[-max_len:]
        n_in += len(prompt_ids)
        conts = [tokenizer(" " + o, add_special_tokens=False).input_ids for o in q.options]
        L = len(prompt_ids) + max(len(c) for c in conts)
        ids = torch.full((len(conts), L), tokenizer.pad_token_id or 0, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, c in enumerate(conts):
            seq = prompt_ids + c
            ids[i, : len(seq)] = torch.tensor(seq)
            att[i, : len(seq)] = 1
        logp = torch.log_softmax(model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float(), -1)
        scores = []
        for i, c in enumerate(conts):
            pos = torch.arange(len(prompt_ids) - 1, len(prompt_ids) - 1 + len(c), device=device)
            scores.append(logp[i, pos, torch.tensor(c, device=device)].sum().item())
        s = np.array(scores)
        e = np.exp(s - s.max())
        probs[q.qid] = e / e.sum()
    return Prediction(probs, (time.perf_counter() - t0) * 1000, n_in)


def load(device=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from er.device import pick_device
    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(device).eval()
    return model, tok
