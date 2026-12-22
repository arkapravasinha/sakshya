"""Typed decision schema: one state, one or more typed questions."""

from dataclasses import dataclass, field
from typing import Literal

Kind = Literal["boolean", "choice", "score", "integer"]
KINDS = ("boolean", "choice", "score", "integer")
MIN_OPTIONS, MAX_OPTIONS = 2, 32
MAX_INTEGER = 1000


@dataclass
class Question:
    qid: str
    instructions: str
    kind: Kind
    options: list[str]
    definitions: list[str] | None
    answer: int
    soft: list[float] | None = None


@dataclass
class DecisionExample:
    state: str
    questions: list[Question] = field(default_factory=list)
    source: str = ""
    group_id: str | None = None
    split: str | None = None


def _validate_question(qq: Question) -> None:
    if qq.kind not in KINDS:
        raise ValueError(f"question {qq.qid!r}: unknown kind {qq.kind!r}")
    if qq.kind == "integer":
        if qq.options:
            raise ValueError(f"question {qq.qid!r}: integer questions take no options, got {len(qq.options)}")
        if not 0 <= qq.answer <= MAX_INTEGER:
            raise ValueError(f"question {qq.qid!r}: integer answer {qq.answer} outside 0..{MAX_INTEGER}")
        return
    n = len(qq.options)
    if qq.kind == "boolean" and n != 2:
        raise ValueError(f"question {qq.qid!r}: boolean needs exactly 2 options, got {n}")
    if not MIN_OPTIONS <= n <= MAX_OPTIONS:
        raise ValueError(f"question {qq.qid!r}: needs {MIN_OPTIONS}-{MAX_OPTIONS} options, got {n}")
    if not 0 <= qq.answer < n:
        raise ValueError(f"question {qq.qid!r}: answer index {qq.answer} out of range for {n} options")
    if qq.definitions is not None and len(qq.definitions) != n:
        raise ValueError(f"question {qq.qid!r}: {len(qq.definitions)} definitions for {n} options")
    if qq.soft is not None:
        if len(qq.soft) != n:
            raise ValueError(f"question {qq.qid!r}: {len(qq.soft)} soft labels for {n} options")
        if abs(sum(qq.soft) - 1.0) > 1e-3 or min(qq.soft) < 0:
            raise ValueError(f"question {qq.qid!r}: soft labels must be non-negative and sum to 1")


def validate(ex: DecisionExample) -> None:
    """Raise ValueError if the example breaks the schema."""
    if not ex.questions:
        raise ValueError("example has no questions")
    for qq in ex.questions:
        _validate_question(qq)
