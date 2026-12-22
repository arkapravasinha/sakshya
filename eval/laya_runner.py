"""Laya comparator. The engine is injected: `engine(state, questions) -> {qid: {"probabilities": {...}}}`.

The real engine comes from the vendor's `laya` PyPI package (`laya.Router().predict(state, questions,
model=...)`), installed only with the user's approval; see `load_engine`. Questions use the typed-decisions
JSON shape (noul / choice / score with criteria), which is the shape Laya's README documents.
"""

import time

import numpy as np

from er.data.schema import DecisionExample
from er.eval.predict import Prediction

ENGLISH_LIMIT = 512


def to_td_questions(ex: DecisionExample) -> dict:
    out = {}
    for q in ex.questions:
        if q.kind == "integer":
            continue
        spec = {"type": {"boolean": "noul", "choice": "choice", "score": "score"}[q.kind],
                "instructions": q.instructions}
        if q.definitions is not None:
            spec["criteria"] = list(q.definitions) if q.kind == "score" else dict(zip(q.options, q.definitions))
        elif q.kind == "choice":
            spec["criteria"] = {o: o for o in q.options}
        out[q.qid] = spec
    return out


def predict(ex: DecisionExample, engine, tokenizer, max_tokens: int = ENGLISH_LIMIT) -> Prediction:
    """Run one state; `tokenizer` counts input tokens (Laya's own tokenizer for real runs)."""
    questions = to_td_questions(ex)
    n_tokens = len(tokenizer(ex.state, add_special_tokens=False).input_ids)
    t0 = time.perf_counter()
    res = engine(ex.state, questions)
    ms = (time.perf_counter() - t0) * 1000
    answers = res.get("answers", res)   # laya >= 0.5 wraps answers; older/fake engines don't
    probs = {}
    for q in ex.questions:
        if q.qid not in questions:
            continue
        a = answers[q.qid]
        if "probabilities" in a:
            got = a["probabilities"]
        else:                            # noul: scalar P(true)
            got = {"true": float(a["noul"]), "false": 1.0 - float(a["noul"])}
        names = q.options
        if q.kind == "boolean":   # our yes/no option names -> Laya's true/false keys
            names = [{"yes": "true", "no": "false"}.get(o, o) for o in q.options]
        p = np.array([float(got.get(o, 0.0)) for o in names])
        probs[q.qid] = p / p.sum() if p.sum() > 0 else np.full(len(p), 1 / len(p))
    return Prediction(probs, ms, n_tokens, truncated=n_tokens > max_tokens)


def load_engine(checkpoint: str = "default"):
    """Real Laya engine. Requires the user-approved `laya` package."""
    import laya  # noqa: PLC0415 - optional, user-approved dependency

    router = laya.Router()
    kw = {} if checkpoint == "default" else {"model": checkpoint}
    return lambda state, questions: router.predict(state, questions, **kw)
