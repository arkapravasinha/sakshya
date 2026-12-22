import math
import time

import numpy as np
import pytest
import torch

from er.data.schema import DecisionExample, Question
from er.eval.metrics import (accuracy, brier, definition_follow_rate, ece, escalate_precision, kl_from_gold,
                             paraphrase_consistency)
from er.eval.predict import Prediction


def test_accuracy():
    assert accuracy(np.array([0, 1, 2]), np.array([0, 1, 1])) == pytest.approx(2 / 3)


def test_ece_perfectly_calibrated_is_zero():
    assert ece(np.array([1.0, 1.0, 0.95]), np.array([1, 1, 1]), n_bins=10) == pytest.approx(0.05 / 3)


def test_ece_overconfident():
    assert ece(np.array([0.9] * 10), np.array([1] * 5 + [0] * 5)) == pytest.approx(0.4)


def test_ece_uses_ten_bins_by_default():
    # 0.55 and 0.58 share card bin 5 with 10 bins: mean conf 0.565, hits 1/2 -> |0.5 - 0.565| = 0.065
    assert ece(np.array([0.55, 0.58]), np.array([1, 0])) == pytest.approx(0.065)


def test_brier_is_multiclass_sum_like_card():
    p = [np.array([0.8, 0.2]), np.array([0.1, 0.6, 0.3])]
    g = [np.array([1.0, 0.0]), np.array([0.0, 1.0, 0.0])]
    assert brier(p, g) == pytest.approx(((0.04 + 0.04) + (0.01 + 0.16 + 0.09)) / 2)


def test_kl_from_gold_matches_card_formula():
    p = [np.array([0.5, 0.5])]
    g = [np.array([0.9, 0.1])]
    expected = 0.9 * math.log(0.9 / 0.5) + 0.1 * math.log(0.1 / 0.5)
    assert kl_from_gold(p, g) == pytest.approx(expected)


def test_kl_from_gold_floors_zero_predictions():
    assert kl_from_gold([np.array([1.0, 0.0])], [np.array([0.5, 0.5])]) == pytest.approx(
        0.5 * math.log(0.5) + 0.5 * math.log(0.5 / 1e-9))


def test_consistency_ignores_singletons():
    assert paraphrase_consistency(np.array([1, 1, 0, 2]), ["a", "a", "b", None]) == 1.0


def test_consistency_detects_disagreement():
    assert paraphrase_consistency(np.array([1, 0, 2, 2]), ["a", "a", "b", "b"]) == 0.5


def test_escalate_precision_nan_when_none():
    assert math.isnan(escalate_precision(np.array([False, False]), np.array([1, 0])))


def test_escalate_precision_fraction_wrong():
    assert escalate_precision(np.array([True, True, False]), np.array([0, 1, 0])) == 0.5


def test_definition_follow_rate():
    assert definition_follow_rate(np.array([2, 0, 1]), np.array([2, 1, 1])) == pytest.approx(2 / 3)


# --- comparators -------------------------------------------------------------

TWO_Q = DecisionExample("The deploy failed twice.", [
    Question("ok", "Did it succeed?", "boolean", ["false", "true"], ["it failed", "it worked"], 0),
    Question("sev", "How bad?", "score", ["0", "1", "2"], ["fine", "minor", "major"], 2),
], "t")


def test_zero_shot_probs_sum_to_one_per_question(tok):
    from transformers import AutoConfig, AutoModelForCausalLM

    from eval.zero_shot import predict
    from tests.conftest import TINY
    cfg = AutoConfig.from_pretrained("Qwen/Qwen3-0.6B")
    for k, v in TINY.items():
        setattr(cfg, k, v)
    torch.manual_seed(0)
    lm = AutoModelForCausalLM.from_config(cfg).eval()
    pred = predict(TWO_Q, lm, tok)
    assert set(pred.probs) == {"ok", "sev"}
    assert all(p.sum() == pytest.approx(1.0, abs=1e-5) for p in pred.probs.values())
    assert pred.probs["sev"].shape == (3,) and pred.input_tokens > 0


def test_laya_adapter_builds_typed_questions():
    from eval.laya_runner import to_td_questions
    q = to_td_questions(TWO_Q)
    assert q["ok"] == {"type": "noul", "instructions": "Did it succeed?",
                       "criteria": {"false": "it failed", "true": "it worked"}}
    assert q["sev"]["type"] == "score" and q["sev"]["criteria"] == ["fine", "minor", "major"]


def test_laya_adapter_parses_answers_and_flags_truncation(tok):
    from eval.laya_runner import predict

    def fake_engine(state, questions):
        return {"ok": {"probabilities": {"false": 0.8, "true": 0.2}},
                "sev": {"probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}}}

    long_ex = DecisionExample("word " * 700, TWO_Q.questions, "t")
    pred = predict(long_ex, fake_engine, tok, max_tokens=512)
    assert pred.probs["ok"].tolist() == pytest.approx([0.8, 0.2]) and pred.truncated
    assert not predict(TWO_Q, fake_engine, tok, max_tokens=512).truncated


def test_speed_reports_median_and_tokens():
    from eval.speed import measure

    def slow(ex):
        time.sleep(0.01)
        return Prediction({}, 0.0, 42)

    r = measure(slow, [TWO_Q] * 5, warmup=1, runs=5)
    assert 9 <= r["median_ms"] <= 30 and r["mean_input_tokens"] == 42 and r["p90_ms"] >= r["median_ms"]


def test_laya_adapter_reads_real_v05_payload(tok):
    """Laya 0.5.12 wraps answers in "answers" and gives noul as a scalar P(true)."""
    from eval.laya_runner import predict

    def real_shape(state, questions):
        return {"model": "laya-rl-agent", "routing": {"model": "english"},
                "answers": {"ok": {"type": "noul", "noul": 0.3, "confidence": 0.4},
                            "sev": {"type": "score", "score": 1.6,
                                    "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}}}}

    pred = predict(TWO_Q, real_shape, tok)
    assert pred.probs["ok"].tolist() == pytest.approx([0.7, 0.3])
    assert pred.probs["sev"].tolist() == pytest.approx([0.1, 0.2, 0.7])


def test_laya_adapter_maps_yes_no_options_to_noul(tok):
    from eval.laya_runner import predict
    ex = DecisionExample("s", [Question("tox", "Is this toxic?", "boolean", ["yes", "no"], None, 1)], "t")
    pred = predict(ex, lambda s, q: {"answers": {"tox": {"type": "noul", "noul": 0.1}}}, tok)
    assert pred.probs["tox"].tolist() == pytest.approx([0.1, 0.9])
