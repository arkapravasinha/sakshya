import math

import pytest
import torch

from er.data.schema import DecisionExample, Question
from er.model.baseline import SinglePassModel
from er.model.evidence_cell import EvidenceCell, EvidenceRaceModel
from er.model.number_head import NumberHead, soft_target
from er.train.collate import collate
from tests.conftest import make_tiny_backbone


def count_ex(n, with_choice=False):
    qs = [Question("n", "How many items?", "integer", [], None, n)]
    if with_choice:
        qs.append(Question("c", "Many?", "boolean", ["yes", "no"], None, 0))
    return DecisionExample("items: " + "x, " * min(n, 20), qs, "counting")


def race():
    return EvidenceRaceModel(make_tiny_backbone(), EvidenceCell(64, n_heads=4), t_max=3)


def test_soft_target_peaks_at_n_and_sums_to_one():
    t = soft_target(37)
    assert t.shape == (1001,) and int(t.argmax()) == 37
    assert t.sum().item() == pytest.approx(1.0, abs=1e-5)
    # symmetric in log(k+1) space: equal log-distance -> equal mass
    lo, hi = round(math.exp(math.log(38) - 0.1)) - 1, round(math.exp(math.log(38) + 0.1)) - 1
    assert t[lo].item() == pytest.approx(t[hi].item(), rel=0.2)


def test_soft_target_handles_zero_and_max():
    assert int(soft_target(0).argmax()) == 0 and int(soft_target(1000).argmax()) == 1000
    assert soft_target(0).sum().item() == pytest.approx(1.0, abs=1e-5)


def test_number_head_shape():
    assert NumberHead(64)(torch.randn(3, 64)).shape == (3, 1001)


@pytest.mark.parametrize("make", [race, lambda: SinglePassModel(make_tiny_backbone())], ids=["race", "baseline"])
def test_models_handle_mixed_integer_and_choice_batch(make, tok):
    m = make()
    b = collate([count_ex(3, with_choice=True), count_ex(12)], tok)
    loss = m.loss(b)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters() if p.requires_grad)


@pytest.mark.parametrize("make", [race, lambda: SinglePassModel(make_tiny_backbone())], ids=["race", "baseline"])
def test_integer_only_batch_backprops(make, tok):
    m = make()
    m.loss(collate([count_ex(3), count_ex(7)], tok)).backward()


def test_race_integer_loss_is_deep_supervised(tok):
    m = race()
    b = collate([count_ex(5)], tok)
    out = m(b)
    assert out.int_logits.shape == (3, 1, 1001)
    T = 3
    tgt = soft_target(5)
    exp = sum((t + 1) / 6 * -(tgt * out.int_logits[t, 0].log_softmax(-1)).sum() for t in range(T))
    m.lam, m.beta = 0.0, 0.0
    torch.manual_seed(0)
    assert m.loss(b).item() == pytest.approx(exp.item(), rel=1e-4)


def test_decide_integer_returns_int(tok):
    from er.infer.decide import decide, predict_race
    m = race().eval()
    ds = decide(m, count_ex(4, with_choice=True), tok, "careful", b0=2.0)
    assert [d.qid for d in ds] == ["n", "c"]
    assert isinstance(ds[0].answer, int) and 0 <= ds[0].answer <= 1000
    p = predict_race(m, count_ex(4, with_choice=True), tok)
    assert set(p.integers) == {"n"} and set(p.probs) == {"c"}


def test_predict_baseline_fills_integers(tok):
    from er.eval.predict import predict_baseline
    m = SinglePassModel(make_tiny_backbone()).eval()
    p = predict_baseline(m, count_ex(4, with_choice=True), tok)
    assert set(p.integers) == {"n"} and isinstance(p.integers["n"], int) and set(p.probs) == {"c"}
