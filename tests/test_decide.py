import math

import pytest
import torch

from er.data.schema import DecisionExample, Question
from er.infer.decide import (URGENCY, calibrate_b0, conflict_score, decide, decide_batch, predict_race,
                             threshold)
from er.model.evidence_cell import EvidenceCell, EvidenceRaceModel
from tests.conftest import bq, make_tiny_backbone


def stub(script_by_question):
    """Race model whose cell emits scripted evidence: script_by_question[q] = per-option increments each step."""
    m = EvidenceRaceModel(make_tiny_backbone(), EvidenceCell(64, n_heads=4), t_max=8)
    m.eval()
    m._qidx = None

    def step(state, H, H_mask, opt_mask):
        e = torch.zeros(opt_mask.shape)
        qidx = m._qidx
        for b in range(qidx.shape[0]):
            for q, inc in script_by_question.items():
                idx = (qidx[b] == q).nonzero().flatten()
                for k, i in enumerate(idx):
                    e[b, i] = inc[k]
        return state, e.masked_fill(~opt_mask, 0.0)

    orig_init = m.cell.init_state

    def init_state(O, option_qidx):
        m._qidx = option_qidx
        return orig_init(O, option_qidx)

    m.cell.step, m.cell.init_state = step, init_state
    return m


def one_q(kind="choice", options=("a", "b")):
    return bq("some state", list(options), 0, kind=kind)


@pytest.fixture
def ex2():
    return DecisionExample("s", [Question("fast", "F?", "choice", ["x", "y"], None, 0),
                                 Question("slow", "S?", "choice", ["x", "y"], None, 0)], "t")


def test_threshold_formula():
    assert threshold(2, 4, 0.5) == pytest.approx(1.0)
    assert URGENCY == {"careful": 0.0, "balanced": 0.15, "fast": 0.4}


def test_stops_when_margin_crosses(tok):
    d = decide(stub({0: [1.0, 0.0]}), one_q(), tok, "careful", b0=2.0)[0]
    assert d.steps == 2 and d.answer == 0 and not d.escalate
    assert d.probabilities == pytest.approx(torch.tensor([2.0, 0.0]).softmax(0).tolist(), rel=1e-5)
    assert d.probability == pytest.approx(max(d.probabilities))


def test_fast_stops_no_later_than_careful(tok):
    m = stub({0: [0.4, 0.0]})
    assert decide(m, one_q(), tok, "fast", b0=3.0)[0].steps <= decide(m, one_q(), tok, "careful", b0=3.0)[0].steps


def test_escalates_when_never_resolves(tok):
    d = decide(stub({0: [0.1, 0.1]}), one_q(), tok, "careful", b0=2.0, t_cap=8)[0]
    assert d.steps == 8 and d.escalate and d.conflict == pytest.approx(1.0)


def test_unresolved_low_conflict_does_not_escalate(tok):
    d = decide(stub({0: [0.2, 0.0]}), one_q(), tok, "careful", b0=2.0, t_cap=8, escalate_tau=0.9)[0]
    assert d.steps == 8 and not d.escalate


def test_conflict_ignores_padded_options():
    full = conflict_score(torch.tensor([1.0, 0.0, float("-inf")]), 2.0)
    assert full == pytest.approx(conflict_score(torch.tensor([1.0, 0.0]), 2.0))
    p = torch.tensor([1.0, 0.0]).softmax(0)
    ent = -(p * p.log()).sum().item()
    assert full == pytest.approx(0.5 * (1 - 0.5) + 0.5 * ent / math.log(2))
    assert conflict_score(torch.tensor([1.0]), 2.0) == 0.0


def test_questions_stop_independently(tok, ex2):
    ds = decide(stub({0: [1.0, 0.0], 1: [0.3, 0.0]}), ex2, tok, "careful", b0=2.0)
    assert ds[0].steps == 2 and ds[1].steps == 7
    # a stopped question's accumulators freeze: its probabilities reflect A at its own stop step
    assert ds[0].probabilities == pytest.approx(torch.tensor([2.0, 0.0]).softmax(0).tolist(), rel=1e-5)


def test_expected_level_for_score(tok):
    d = decide(stub({0: [1.0, 1.0, -50.0, -50.0]}), one_q("score", ("l0", "l1", "l2", "l3")), tok,
               "careful", b0=2.0, t_cap=1)[0]
    assert d.expected_level == pytest.approx(0.5, abs=1e-4)
    assert decide(stub({0: [1.0, 0.0]}), one_q(), tok, "careful", b0=2.0)[0].expected_level is None


def test_decide_batch_matches_single(tok, ex2):
    m = stub({0: [1.0, 0.0], 1: [0.3, 0.0]})
    batch = decide_batch(m, [ex2, one_q()], tok, urgency="careful", b0=2.0)
    assert [d.steps for d in batch[0]] == [d.steps for d in decide(m, ex2, tok, "careful", b0=2.0)]
    assert [d.qid for d in batch[0]] == ["fast", "slow"] and batch[1][0].steps == 2


def test_integer_questions_decided_alongside_options(tok):
    ex = DecisionExample("s", [Question("n", "How many?", "integer", [], None, 3),
                               Question("c", "C?", "choice", ["x", "y"], None, 0)], "t")
    ds = decide(stub({1: [1.0, 0.0]}), ex, tok, "careful", b0=2.0)
    assert [d.qid for d in ds] == ["n", "c"] and isinstance(ds[0].answer, int) and ds[1].steps == 2


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5, "hasty"])
def test_bad_urgency_rejected(tok, bad):
    with pytest.raises(ValueError):
        decide(stub({0: [1.0, 0.0]}), one_q(), tok, bad)


def test_calibrate_b0_picks_largest_within_budget(tok):
    m = stub({0: [1.0, 0.0]})
    val = [one_q()] * 3
    assert calibrate_b0(m, val, tok, baseline_ms_per_state=1e9, grid=[1.0, 2.0, 4.0]) == 4.0
    assert calibrate_b0(m, val, tok, baseline_ms_per_state=0.0, grid=[1.0, 2.0, 4.0]) == 1.0


def test_predict_race_record(tok, ex2):
    p = predict_race(stub({0: [1.0, 0.0], 1: [0.3, 0.0]}), ex2, tok, urgency="careful", b0=2.0)
    assert set(p.probs) == {"fast", "slow"} and p.steps == {"fast": 2, "slow": 7}
    assert p.escalate == {"fast": False, "slow": False} and p.input_tokens > 0 and p.ms > 0
    assert predict_race(stub({0: [1.0, 0.0], 1: [0.3, 0.0]}), ex2, tok, b0=2.0, ablation="no_loop").steps == \
        {"fast": 1, "slow": 1}


def test_decide_runs_chunked(tok):
    torch.manual_seed(0)
    m = EvidenceRaceModel(make_tiny_backbone(), EvidenceCell(64, n_heads=4), t_max=8, chunked=True).eval()
    ex = DecisionExample("a fairly long state with several words to split into chunks", [
        Question("c", "C?", "choice", ["x", "y", "z"], None, 0),
        Question("n", "How many?", "integer", [], None, 3)], "t")
    ds = decide(m, ex, tok, "balanced", b0=1.0)
    assert len(ds) == 2 and all(1 <= d.steps <= 8 for d in ds)
    assert sum(ds[0].probabilities) == pytest.approx(1.0, rel=1e-5)
