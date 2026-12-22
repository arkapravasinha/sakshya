"""Batching: encode, pad, and keep paraphrase groups together."""

import random
from dataclasses import dataclass, fields

import torch

from er.data.schema import DecisionExample
from er.data.template import encode


@dataclass
class Batch:
    input_ids: torch.Tensor            # (B, L)
    attention_mask: torch.Tensor       # (B, L)
    option_spans: list[list[tuple[int, int]]]
    option_qidx: torch.Tensor          # (B, N_max), -1 = padding
    number_pos: list[list[int | None]]
    targets: torch.Tensor              # (B, N_max) target probability per option, 0 on padding
    q_mask: torch.Tensor               # (B, Q_max) real questions
    kinds: list[list[str]]
    group_ids: list[str | None]
    int_answers: list[list[int | None]]  # integer answers per question (None for option questions)
    prefix_option_spans: list[list[tuple[int, int]]] | None = None  # option lines in the question block
    state_range: list[tuple[int, int]] | None = None                # token span of each row's state
    prefix_len: list[int] | None = None                              # question-block length per row

    def to(self, device) -> "Batch":
        vals = {}
        for f in fields(self):
            v = getattr(self, f.name)
            vals[f.name] = v.to(device) if isinstance(v, torch.Tensor) else v
        return Batch(**vals)


def collate(examples: list[DecisionExample], tokenizer, max_len: int = 2048) -> Batch:
    encs = [encode(e, tokenizer, max_len) for e in examples]
    B = len(examples)
    L = max(len(e.input_ids) for e in encs)
    n_max = max(len(e.option_spans) for e in encs)
    q_max = max(len(e.questions) for e in examples)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids = torch.full((B, L), pad, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    qidx = torch.full((B, n_max), -1, dtype=torch.long)
    tgt = torch.zeros((B, n_max))
    qmask = torch.zeros((B, q_max), dtype=torch.bool)
    for b, (ex, enc) in enumerate(zip(examples, encs)):
        n = len(enc.input_ids)
        ids[b, :n] = torch.tensor(enc.input_ids)
        att[b, :n] = 1
        qidx[b, : len(enc.option_qidx)] = torch.tensor(enc.option_qidx, dtype=torch.long)
        qmask[b, : len(ex.questions)] = True
        flat = []
        for qq in ex.questions:
            if qq.kind == "integer":
                continue
            if qq.soft is not None:
                flat.extend(qq.soft)
            else:
                flat.extend(1.0 if i == qq.answer else 0.0 for i in range(len(qq.options)))
        tgt[b, : len(flat)] = torch.tensor(flat)
    return Batch(
        input_ids=ids, attention_mask=att,
        option_spans=[e.option_spans for e in encs], option_qidx=qidx,
        number_pos=[e.number_pos for e in encs], targets=tgt, q_mask=qmask,
        kinds=[[qq.kind for qq in ex.questions] for ex in examples],
        group_ids=[ex.group_id for ex in examples],
        int_answers=[[qq.answer if qq.kind == "integer" else None for qq in ex.questions] for ex in examples],
        prefix_option_spans=[e.prefix_option_spans for e in encs], state_range=[e.state_range for e in encs],
        prefix_len=[e.prefix_len for e in encs],
    )


def _length(e: DecisionExample) -> int:
    """Cheap character-length proxy for tokenised length."""
    return len(e.state) + sum(len(q.instructions) + sum(map(len, q.options)) +
                              sum(map(len, q.definitions or [])) for q in e.questions)


def group_batches(examples: list[DecisionExample], batch_size: int, seed: int,
                  bucket: int = 64) -> list[list[DecisionExample]]:
    """Pack into batches so each paraphrase group lands in exactly one batch.

    "Sortish" order: shuffle units, sort by length inside windows of `bucket` batches (cuts padding),
    then shuffle the batches.
    """
    units: dict = {}
    for i, e in enumerate(examples):
        units.setdefault(e.group_id if e.group_id else ("solo", i), []).append(e)
    rng = random.Random(seed)
    order = list(units.values())
    rng.shuffle(order)
    window = max(1, bucket * batch_size)
    sorted_units, n = [], 0
    chunk: list = []
    for unit in order:
        chunk.append(unit)
        n += len(unit)
        if n >= window:
            sorted_units += sorted(chunk, key=lambda u: max(map(_length, u)))
            chunk, n = [], 0
    sorted_units += sorted(chunk, key=lambda u: max(map(_length, u)))
    batches, cur = [], []
    for unit in sorted_units:
        if cur and len(cur) + len(unit) > batch_size:
            batches.append(cur)
            cur = []
        cur.extend(unit)
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches
