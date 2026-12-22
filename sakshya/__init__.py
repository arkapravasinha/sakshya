"""Sakshya: typed decisions from a small open model.

    from sakshya import Sakshya
    m = Sakshya.load("path/to/sakshya-0.6b")
    m.decide(state, [{"id": "risk", "question": "How risky?", "kind": "choice",
                      "options": ["low", "high"], "definitions": ["...", "..."]}])
"""

from __future__ import annotations

from pathlib import Path

from er.data.schema import KINDS, DecisionExample, Question, validate
from er.infer.decide import URGENCY, decide

__all__ = ["Sakshya"]
__version__ = "0.6.0"


def _question(q: dict) -> Question:
    kind = q.get("kind", "choice")
    if kind not in KINDS:
        raise ValueError(f"question {q.get('id')!r}: unknown kind {kind!r}; use one of {KINDS}")
    options = [] if kind == "integer" else list(q.get("options", []))
    return Question(str(q["id"]), q.get("question", ""), kind, options, q.get("definitions"), 0)


class Sakshya:
    """Wraps a trained decision model and its tokenizer. Use `Sakshya.load(path)` for released weights."""

    def __init__(self, model, tokenizer, b0: float = 3.0, conf_head=None):
        self.model, self.tokenizer, self.b0, self.conf_head = model.eval(), tokenizer, b0, conf_head

    @classmethod
    def load(cls, path: str | Path, device: str | None = None, confidence_head: bool = False) -> "Sakshya":
        """Load a release folder (config.json, model.safetensors, optional conf_head.safetensors).

        The base Qwen3-0.6B weights come from the Hugging Face cache (downloaded on first use).
        confidence_head=True rescales confidences with the trained head: better calibrated on typed decisions
        zero-shot, worse on general tasks and after fine-tuning. It never changes an answer."""
        from transformers import AutoTokenizer

        from er.device import pick_device
        from er.train.run import build_model
        from sakshya.release import read_conf_head, read_state

        path = Path(path)
        state, cfg = read_state(path)
        model = build_model("race", **cfg.get("model_kw", {}))
        model.load_state_dict(state, strict=False)
        model.to(pick_device(device))
        head = read_conf_head(path) if confidence_head and "conf_head" in cfg else None
        return cls(model, AutoTokenizer.from_pretrained(cfg["base_model"]), b0=cfg.get("b0", 3.0), conf_head=head)

    def decide(self, state: str, questions: list[dict], urgency: str = "balanced") -> dict:
        """One answer per question, keyed by question id.

        choice/boolean/score -> {"answer": option, "probability", "probabilities": {option: p}, "escalate", "steps"}
        integer              -> {"answer": int, "escalate", "steps"}
        `escalate` is True when the model could not settle the question: send those to a person or a bigger model."""
        if urgency not in URGENCY:
            raise ValueError(f"unknown urgency {urgency!r}; use one of {list(URGENCY)}")
        qs = [_question(q) for q in questions]
        ids = [q.qid for q in qs]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate question ids in {ids}")
        ex = DecisionExample(state, qs)
        validate(ex)
        out = {}
        for q, d in zip(qs, decide(self.model, ex, self.tokenizer, urgency, b0=self.b0, conf_head=self.conf_head)):
            r = {"escalate": bool(d.escalate), "steps": int(d.steps)}
            if q.kind == "integer":
                r["answer"] = int(d.answer)
            else:
                r["answer"] = q.options[d.answer]
                r["probability"] = float(d.probabilities[d.answer])
                r["probabilities"] = {o: float(p) for o, p in zip(q.options, d.probabilities)}
            out[q.qid] = r
        return out
