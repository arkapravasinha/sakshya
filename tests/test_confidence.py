import pytest
import torch

from er.model.confidence import KINDS, ConfidenceHead, fit_head, train_confidence, trajectory_features
from tests.conftest import bq


def test_features_fixed_length_regardless_of_steps():
    pooled = torch.randn(64)
    a = trajectory_features(torch.randn(3, 2), 3, pooled, "boolean")
    b = trajectory_features(torch.randn(8, 5), 8, pooled, "choice")
    assert a.shape == b.shape == (1 + 8 + 2 + 1 + len(KINDS) + 64,)
    assert torch.isfinite(a).all()


def test_features_pad_margins_with_last_value():
    A = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
    f = trajectory_features(A, 2, torch.zeros(4), "choice")
    assert f[0] == pytest.approx(3.0)                  # final margin
    assert f[1:9].tolist() == pytest.approx([1.0, 3.0] + [3.0] * 6)
    assert f[11] == pytest.approx(2 / 8)               # steps / T_max


def test_head_outputs_probabilities():
    out = ConfidenceHead(20)(torch.randn(7, 20) * 10)
    assert out.shape == (7,) and ((out > 0) & (out < 1)).all()


def test_head_learns_separable_signal():
    torch.manual_seed(0)
    X = torch.randn(512, 10)
    y = (X[:, 0] + 0.3 * X[:, 1] > 0).float()
    head = fit_head(X, y, epochs=60)
    with torch.no_grad():
        s = head(X)
    pos, neg = s[y == 1], s[y == 0]
    auc = (pos[:, None] > neg[None, :]).float().mean().item()
    assert auc > 0.9


def test_train_confidence_rejects_non_calib(tok):
    ex = bq("s", ["a", "b"], 0)
    ex.split = "val"
    with pytest.raises(ValueError):
        train_confidence(None, [ex], tok)


def test_collect_features_from_race(tok):
    from er.model.confidence import collect_features
    from tests.test_decide import stub
    exs = [bq("s1", ["a", "b"], 0), bq("s2", ["a", "b"], 1)]
    X, y = collect_features(stub({0: [1.0, 0.0]}), exs, tok, urgency="careful", b0=2.0)
    assert X.shape == (2, 1 + 8 + 2 + 1 + len(KINDS) + 64) and y.tolist() == [1.0, 0.0]


def test_decide_uses_conf_head_to_recalibrate(tok):
    from er.infer.decide import decide
    from tests.test_decide import stub

    class Const(torch.nn.Module):
        def forward(self, f):
            return torch.full(f.shape[:-1], 0.9)
    ex = bq("s", ["a", "b", "c"], 0)
    d = decide(stub({0: [1.0, 0.5, 0.0]}), ex, tok, "careful", b0=1.0, conf_head=Const())[0]
    raw = torch.tensor([2.0, 1.0, 0.0]).softmax(0)  # stops at t=2 (margin 1 >= b0)
    rest = raw[1:] / raw[1:].sum() * 0.1
    assert d.answer == 0 and d.probability == pytest.approx(0.9)
    assert d.probabilities == pytest.approx([0.9, *rest.tolist()], rel=1e-5)


def test_head_save_load_roundtrip(tmp_path):
    from er.model.confidence import load_head, save_head
    h = fit_head(torch.randn(32, 6), (torch.rand(32) > 0.5).float(), epochs=1)
    save_head(h, tmp_path / "conf_head.pt")
    x = torch.randn(4, 6)
    assert torch.allclose(load_head(tmp_path / "conf_head.pt")(x), h(x))


def test_run_all_loads_head_unless_raw_softmax(tmp_path):
    from er.model.confidence import save_head
    from eval.run_all import conf_head_for
    assert conf_head_for(str(tmp_path), "none") is None
    save_head(fit_head(torch.randn(8, 6), torch.ones(8), epochs=1), tmp_path / "conf_head.pt")
    assert conf_head_for(str(tmp_path), "none") is not None
    assert conf_head_for(str(tmp_path), "raw_softmax") is None


def test_recalibrate_never_changes_the_chosen_option():
    """A low head confidence must lower the confidence, not flip the answer (td_test bug: 793 flips)."""
    from er.infer.decide import RaceRecord, _recalibrate

    class Const(torch.nn.Module):
        def __init__(self, c):
            super().__init__()
            self.c = c

        def forward(self, f):
            return torch.full(f.shape[:-1], self.c)
    p = torch.tensor([0.5, 0.45, 0.05])
    r = RaceRecord(torch.tensor([2.0, 1.9, 0.0]), 1, True, False, torch.tensor([[2.0, 1.9, 0.0]]))
    for c in (0.05, 0.2, 0.34, 0.6):
        q = _recalibrate(p, r, torch.zeros(4), "choice", Const(c))
        assert int(q.argmax()) == 0, (c, q.tolist())
        assert float(q.sum()) == pytest.approx(1.0)
        assert float(q[0]) == pytest.approx(max(c, 1 / 3), abs=1e-3)
