import pytest
import torch

from er.data.schema import DecisionExample, Question
from er.model.evidence_cell import EvidenceCell, EvidenceRaceModel
from er.model.losses import target_ce
from er.train.collate import collate
from tests.conftest import make_tiny_backbone


@pytest.fixture
def tiny_race():
    torch.manual_seed(0)
    return EvidenceRaceModel(make_tiny_backbone(), EvidenceCell(64, n_heads=4, n_mem=8), t_max=4)


@pytest.fixture
def two_question_batch(tok):
    ex = DecisionExample("s", [Question("a", "A?", "boolean", ["yes", "no"], None, 1),
                               Question("b", "B?", "choice", ["x", "y", "z"], None, 2)], "t")
    return collate([ex], tok)


def test_race_output_shapes(tiny_race, tiny_batch_mixed):
    out = tiny_race(tiny_batch_mixed, t_max=5)
    assert out.A.shape == (5, 2, 3) and out.e.shape == (5, 2, 3)
    assert torch.isinf(out.A[:, 1, 2]).all() and (out.A[:, 1, 2] < 0).all()


def test_params_independent_of_t_max(tiny_race, tiny_batch_mixed):
    n = sum(p.numel() for p in tiny_race.parameters())
    tiny_race(tiny_batch_mixed, t_max=16)
    assert sum(p.numel() for p in tiny_race.parameters()) == n


def test_A_is_cumsum_of_e(tiny_race, tiny_batch_mixed):
    out = tiny_race(tiny_batch_mixed, t_max=4)
    m = out.opt_mask
    assert torch.allclose(out.A[:, m], out.e.cumsum(0)[:, m], atol=1e-5)


def test_padded_evidence_is_zero(tiny_race, tiny_batch_mixed):
    assert (tiny_race(tiny_batch_mixed, t_max=3).e[:, 1, 2] == 0).all()


def test_padded_options_zero_probability(tiny_race, tiny_batch_mixed):
    p = tiny_race(tiny_batch_mixed, t_max=3).A[-1].softmax(-1)
    assert p[1, 2] == 0


def test_questions_do_not_leak_probability(tiny_race, two_question_batch):
    out = tiny_race(two_question_batch, t_max=3)
    for q in (0, 1):
        m = out.option_qidx[0] == q
        assert out.A[-1, 0, m].softmax(-1).sum().item() == pytest.approx(1.0)


def test_deep_supervision_matches_formula(tiny_race, tiny_batch_mixed, monkeypatch):
    T = 3
    tiny_race.t_max, tiny_race.lam = T, 0.0
    const = torch.tensor([[0.5, -0.2, 0.1], [0.3, 0.1, 0.0]])

    def fake_step(state, H, H_mask, opt_mask):
        return state, const.masked_fill(~opt_mask, 0.0)

    monkeypatch.setattr(tiny_race.cell, "step", fake_step)
    b = tiny_batch_mixed
    pad = b.option_qidx < 0
    expected = 0.0
    for t in range(1, T + 1):
        A_t = (const * t).masked_fill(pad, float("-inf"))
        expected += t / sum(range(1, T + 1)) * target_ce(A_t, b.targets, b.option_qidx).item()
    assert tiny_race.loss(b).item() == pytest.approx(expected, rel=1e-5)


def test_commit_penalty_only_when_already_right(tiny_race, tiny_batch_mixed, monkeypatch):
    T = 3
    tiny_race.t_max, tiny_race.lam, tiny_race.commit_margin = T, 1.0, 0.5
    # row 0 gold = option 2; row 1 gold = option 0. Evidence favours gold by 1.0 per step.
    const = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    monkeypatch.setattr(tiny_race.cell, "step", lambda s, H, Hm, om: (s, const.masked_fill(~om, 0.0)))
    with_pen = tiny_race.loss(tiny_batch_mixed).item()
    tiny_race.lam = 0.0
    without = tiny_race.loss(tiny_batch_mixed).item()
    # steps 2 and 3 are already right with margin >= 0.5 for both rows: penalty = mean |e| sum = 1.0
    assert with_pen - without == pytest.approx(1.0, rel=1e-5)


def test_loss_backprops_into_cell(tiny_race, tiny_batch_mixed):
    tiny_race.loss(tiny_batch_mixed).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in tiny_race.cell.parameters())


@pytest.fixture
def tiny_chunked():
    torch.manual_seed(0)
    return EvidenceRaceModel(make_tiny_backbone(), EvidenceCell(64, n_heads=4, n_mem=8), t_max=4, chunked=True).eval()


def _state_pair(tok):
    from tests.conftest import bq
    a = bq("one two three four five six seven eight nine ten eleven twelve red red red red", ["x", "y"], 0)
    b = bq("one two three four five six seven eight nine ten eleven twelve blue blue blue blue", ["x", "y"], 0)
    ba, bb = collate([a], tok), collate([b], tok)
    assert ba.input_ids.shape == bb.input_ids.shape
    return ba, bb


def test_chunked_step1_ignores_later_chunks(tiny_chunked, tok):
    ba, bb = _state_pair(tok)
    with torch.no_grad():
        ea, eb = tiny_chunked(ba).e, tiny_chunked(bb).e
    assert torch.allclose(ea[0], eb[0], atol=1e-5)          # step 1 read only the shared first chunk
    assert not torch.allclose(ea[-1], eb[-1], atol=1e-5)    # the last chunk differs, so its evidence does


def test_unchunked_still_sees_whole_state_at_step1(tiny_race, tok):
    ba, bb = _state_pair(tok)
    with torch.no_grad():
        ea, eb = tiny_race.eval()(ba).e, tiny_race(bb).e
    assert not torch.allclose(ea[0], eb[0], atol=1e-5)


def test_chunked_beyond_T_repeats_last_chunk(tiny_chunked, tiny_batch_mixed):
    with torch.no_grad():
        out = tiny_chunked(tiny_batch_mixed, t_max=6)
    assert out.A.shape[0] == 6 and torch.isfinite(out.e).all()


def test_chunked_loss_backprops(tiny_chunked, tiny_batch_mixed):
    tiny_chunked.train()
    loss = tiny_chunked.loss(tiny_batch_mixed)
    loss.backward()
    assert torch.isfinite(loss)
    assert tiny_chunked.cell.evidence.weight.grad is not None


def test_chunked_empty_state_is_finite(tiny_chunked, tok):
    from tests.conftest import bq
    with torch.no_grad():
        out = tiny_chunked(collate([bq("", ["a", "b", "c"], 1)], tok))
    assert torch.isfinite(out.e).all()
