import math

import pytest

from er.model.evidence_cell import EvidenceCell, EvidenceRaceModel
from sakshya import Sakshya
from tests.conftest import make_tiny_backbone


@pytest.fixture(scope="module")
def tiny(tok):
    m = EvidenceRaceModel(make_tiny_backbone(), EvidenceCell(64, n_heads=4), t_max=8).eval()
    return Sakshya(m, tok)


QUESTIONS = [
    {"id": "risk", "question": "How risky is this run?", "kind": "choice", "options": ["low", "medium", "high"],
     "definitions": ["No action needed.", "Watch it.", "Stop it now."]},
    {"id": "page", "question": "Page the on-call?", "kind": "boolean", "options": ["no", "yes"]},
    {"id": "errors", "question": "How many tool errors are there?", "kind": "integer"},
]


def test_decide_returns_one_typed_answer_per_question(tiny):
    out = tiny.decide("tool error, tool error, retry ok", QUESTIONS)
    assert list(out) == ["risk", "page", "errors"]
    assert out["risk"]["answer"] in ["low", "medium", "high"]
    assert out["page"]["answer"] in ["no", "yes"]
    assert isinstance(out["errors"]["answer"], int) and 0 <= out["errors"]["answer"] <= 1000


def test_choice_probabilities_name_every_option_and_sum_to_one(tiny):
    r = tiny.decide("state", QUESTIONS[:1])["risk"]
    assert set(r["probabilities"]) == {"low", "medium", "high"}
    assert math.isclose(sum(r["probabilities"].values()), 1.0, abs_tol=1e-4)
    assert r["probability"] == pytest.approx(r["probabilities"][r["answer"]], abs=1e-6)
    assert isinstance(r["escalate"], bool) and 1 <= r["steps"] <= 8


def test_integer_answers_carry_no_option_probabilities(tiny):
    r = tiny.decide("a b c", QUESTIONS[2:])["errors"]
    assert "probabilities" not in r


def test_bad_questions_are_rejected_with_a_clear_message(tiny):
    with pytest.raises(ValueError, match="kind"):
        tiny.decide("s", [{"id": "x", "question": "?", "kind": "essay", "options": ["a", "b"]}])
    with pytest.raises(ValueError, match="2 options"):
        tiny.decide("s", [{"id": "x", "question": "?", "kind": "boolean", "options": ["a", "b", "c"]}])
    with pytest.raises(ValueError, match="duplicate"):
        tiny.decide("s", [QUESTIONS[0], QUESTIONS[0]])


def test_unknown_urgency_is_rejected(tiny):
    with pytest.raises(ValueError, match="urgency"):
        tiny.decide("s", QUESTIONS[:1], urgency="ludicrous")
