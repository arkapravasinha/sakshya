import pytest
import torch

from er.model.baseline import SinglePassModel
from er.model.losses import consistency_kl
from er.train.collate import collate
from tests.conftest import bq, make_tiny_backbone

QIDX = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 1, 1, 1]])


def test_consistency_zero_for_identical_rows():
    lg = torch.tensor([[1.0, 0.0, 0.3, 0.2, 0.1]] * 2)
    assert consistency_kl(lg, QIDX, ["g", "g"]).item() == pytest.approx(0.0, abs=1e-7)


def test_consistency_positive_for_disagreeing_pair():
    lg = torch.tensor([[2.0, 0.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0, 0.0]])
    p, q = torch.tensor([2.0, 0.0]).softmax(0), torch.tensor([0.0, 2.0]).softmax(0)
    sym = 0.5 * ((p * (p / q).log()).sum() + (q * (q / p).log()).sum())
    # question 0 disagrees, question 1 identical -> mean over the two matching questions
    assert consistency_kl(lg, QIDX, ["g", "g"]).item() == pytest.approx(sym.item() / 2, rel=1e-5)


def test_consistency_ignores_none_groups():
    lg = torch.tensor([[2.0, 0.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0, 0.0]])
    assert consistency_kl(lg, QIDX, [None, None]).item() == 0.0
    assert consistency_kl(lg, QIDX, ["a", "b"]).item() == 0.0


def test_consistency_handles_padding():
    lg = torch.tensor([[2.0, 0.0, float("-inf")], [0.0, 2.0, float("-inf")]])
    qi = torch.tensor([[0, 0, -1], [0, 0, -1]])
    v = consistency_kl(lg, qi, ["g", "g"])
    assert torch.isfinite(v) and v.item() > 0


@pytest.mark.parametrize("which", ["baseline", "race"])
def test_models_add_beta_times_consistency(which, tok):
    exs = [bq("The colour is red.", ["warm", "cool"], 0, group_id="g"),
           bq("Colour: red, it is.", ["warm", "cool"], 0, group_id="g")]
    b = collate(exs, tok)
    torch.manual_seed(0)
    bb = make_tiny_backbone()
    if which == "baseline":
        m = SinglePassModel(bb, beta=0.0)
        final = lambda: m(b)
    else:
        from er.model.evidence_cell import EvidenceCell, EvidenceRaceModel
        m = EvidenceRaceModel(bb, EvidenceCell(64, n_heads=4), t_max=2, lam=0.0, beta=0.0)
        final = lambda: m(b).A[-1]
    m.eval()
    with torch.no_grad():
        base = m.loss(b).item()
        m.beta = 2.0
        kl = consistency_kl(final(), b.option_qidx, b.group_ids).item()
        assert kl > 0
        assert m.loss(b).item() == pytest.approx(base + 2.0 * kl, rel=1e-4)
