import math

import pytest
import torch
import torch.nn.functional as F

from er.data.schema import DecisionExample, Question
from er.model.baseline import SinglePassModel
from er.model.losses import per_question_probs, target_ce
from er.train.collate import collate, group_batches
from er.train.loop import TrainConfig, train
from tests.conftest import bq, make_tiny_backbone


# --- collate ---------------------------------------------------------------

def test_collate_pads_and_keeps_spans(tok, mixed_examples):
    b = collate(mixed_examples, tok)
    assert b.input_ids.shape[0] == 2 and b.input_ids.shape == b.attention_mask.shape
    assert b.attention_mask[1].sum() < b.attention_mask.shape[1]  # shorter row is padded
    assert b.option_qidx.tolist() == [[0, 0, 0], [0, 0, -1]]
    assert len(b.option_spans[0]) == 3 and len(b.option_spans[1]) == 2


def test_collate_uses_soft_targets_when_present(tok):
    ex = bq("s", ["a", "b"], 0, soft=[0.7, 0.3])
    assert collate([ex], tok).targets[0].tolist() == pytest.approx([0.7, 0.3])


def test_collate_one_hot_targets(tok, mixed_examples):
    t = collate(mixed_examples, tok).targets
    assert t.tolist() == [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]


def test_collate_multi_question_qidx(tok):
    ex = DecisionExample("s", [Question("a", "A?", "boolean", ["yes", "no"], None, 1),
                               Question("b", "B?", "choice", ["x", "y", "z"], None, 2)], "t")
    b = collate([ex], tok)
    assert b.option_qidx.tolist() == [[0, 0, 1, 1, 1]] and b.q_mask.tolist() == [[True, True]]
    assert b.targets.tolist() == [[0, 1, 0, 0, 1]]


# --- losses ----------------------------------------------------------------

def test_target_ce_softmax_is_per_question():
    logits = torch.tensor([[2.0, 0.0, 5.0, 5.0]])
    qidx = torch.tensor([[0, 0, 1, 1]])
    tgt = torch.tensor([[1.0, 0.0, 0.5, 0.5]])
    expected = (F.cross_entropy(torch.tensor([[2.0, 0.0]]), torch.tensor([0])).item() + math.log(2)) / 2
    assert target_ce(logits, tgt, qidx).item() == pytest.approx(expected, rel=1e-5)


def test_target_ce_ignores_padding():
    logits = torch.tensor([[1.0, 0.0, float("-inf")]])
    qidx = torch.tensor([[0, 0, -1]])
    tgt = torch.tensor([[1.0, 0.0, 0.0]])
    assert torch.isfinite(target_ce(logits, tgt, qidx))


def test_per_question_probs_sum_to_one():
    logits = torch.tensor([[2.0, 0.0, 5.0, 1.0, 0.0]])
    probs = per_question_probs(logits, torch.tensor([[0, 0, 1, 1, 1]]))
    assert len(probs[0]) == 2 and all(p.sum() == pytest.approx(1.0) for p in probs[0])


# --- baseline --------------------------------------------------------------

def test_baseline_padded_options_get_minus_inf(tiny_backbone, tiny_batch_mixed):
    logits = SinglePassModel(tiny_backbone)(tiny_batch_mixed)
    assert torch.isinf(logits[1, 2]) and logits[1, 2] < 0
    assert torch.isfinite(logits[0]).all()


# --- batching / training ---------------------------------------------------

def test_group_batches_keep_groups_together():
    exs = [bq(f"s{i}", ["a", "b"], 0, group_id=f"g{i // 4}") for i in range(20)] + [bq("x", ["a", "b"], 0)]
    batches = group_batches(exs, batch_size=8, seed=0)
    where = {}
    for bi, batch in enumerate(batches):
        for e in batch:
            if e.group_id:
                assert where.setdefault(e.group_id, bi) == bi
    assert sum(len(b) for b in batches) == 21


def test_group_batches_bucket_by_length():
    import random as _r
    rng = _r.Random(1)
    exs = [bq("w " * rng.choice([5, 400]), ["a", "b"], 0) for _ in range(256)]
    batches = group_batches(exs, batch_size=8, seed=0)
    def pad_ratio(bs):
        real = sum(len(e.state) for b in bs for e in b)
        return sum(max(len(e.state) for e in b) * len(b) for b in bs) / real
    assert sum(len(b) for b in batches) == 256
    assert pad_ratio(batches) < 1.1
    assert group_batches(exs, 8, seed=0) == batches and group_batches(exs, 8, seed=1) != batches


def _race(bb):
    from er.model.evidence_cell import EvidenceCell, EvidenceRaceModel
    return EvidenceRaceModel(bb, EvidenceCell(bb.d, n_heads=4), t_max=3)


@pytest.mark.parametrize("make,lr", [(SinglePassModel, 1e-3), (_race, 1e-3)], ids=["baseline", "race"])
def test_train_overfits_tiny_set(make, lr, tiny_backbone, eight_examples, tok, tmp_path):
    cfg = TrainConfig(lr=lr, batch_size=8, grad_accum=1, epochs=60, out_dir=str(tmp_path), dtype="float32",
                      device="cpu", log_every=1000)
    model = make(tiny_backbone)
    path = train(model, cfg, eight_examples, eight_examples, tok)
    assert path.exists()
    model.eval()
    with torch.no_grad():
        assert model.loss(collate(eight_examples, tok)).item() < 0.1


def test_micro_batches_respect_token_budget(tok):
    from er.train.loop import micro_batches
    exs = [bq("word " * n, ["a", "b"], 0) for n in (10, 400, 20, 600)]
    mbs = micro_batches(exs, tok, max_len=2048, budget=800)
    assert sum(len(b.group_ids) for b, _ in mbs) == 4
    assert all(b.input_ids.numel() <= 800 or len(b.group_ids) == 1 for b, _ in mbs)
    assert sum(w for _, w in mbs) == pytest.approx(1.0)


def test_backbone_gradient_checkpointing_flag():
    from er.model.backbone import Backbone
    from tests.conftest import TINY
    bb = Backbone(config_override=TINY, gradient_checkpointing=True)
    assert bb.model.base_model.model.is_gradient_checkpointing


def test_interrupted_run_resumes_to_same_weights(eight_examples, tok, tmp_path):
    import json as _json
    base = dict(lr=1e-3, batch_size=4, grad_accum=1, epochs=3, dtype="float32", device="cpu", log_every=1,
                eval_every=1000, save_every=1)
    full = SinglePassModel(make_tiny_backbone())
    train(full, TrainConfig(out_dir=str(tmp_path / "a"), **base), eight_examples, eight_examples[:2], tok)

    first = SinglePassModel(make_tiny_backbone())
    train(first, TrainConfig(out_dir=str(tmp_path / "b"), max_steps=3, **base), eight_examples,
          eight_examples[:2], tok)
    assert (tmp_path / "b" / "resume.pt").exists()
    resumed = SinglePassModel(make_tiny_backbone())
    train(resumed, TrainConfig(out_dir=str(tmp_path / "b"), **base), eight_examples, eight_examples[:2], tok)

    for (k, v), (_, w) in zip(full.state_dict().items(), resumed.state_dict().items()):
        assert torch.allclose(v, w, atol=1e-5), k
    recs = [_json.loads(x) for x in (tmp_path / "b" / "progress.jsonl").read_text().splitlines()]
    kinds = [r["kind"] for r in recs]
    assert kinds.count("start") == 2 and "resume" in kinds and recs[-1]["kind"] == "done"
    steps = [r["step"] for r in recs if r["kind"] == "train"]
    assert steps == sorted(steps) and steps[-1] == 6
    assert all("total_steps" in r for r in recs if r["kind"] == "start")


def test_logged_loss_is_mean_example_loss(eight_examples, tok, tmp_path):
    import json as _json
    from er.train.loop import evaluate_loss
    cfg = TrainConfig(lr=0.0, batch_size=4, grad_accum=2, epochs=1, dtype="float32", device="cpu", log_every=1,
                      eval_every=1000, out_dir=str(tmp_path))
    m = SinglePassModel(make_tiny_backbone())
    train(m, cfg, eight_examples, eight_examples[:2], tok)
    logged = [_json.loads(x) for x in (tmp_path / "progress.jsonl").read_text().splitlines()]
    loss = next(r["loss"] for r in logged if r["kind"] == "train")
    assert loss == pytest.approx(evaluate_loss(m, eight_examples, tok, cfg, torch.device("cpu")), rel=1e-4)


# --- stability: LR schedule, spike guard, rollback, loss parts -------------

def test_lr_schedule_warmup_then_cosine():
    from er.train.loop import lr_at
    cfg = TrainConfig(lr=1e-3, warmup_steps=10, lr_min_ratio=0.1)
    assert lr_at(0, cfg, 110) == pytest.approx(1e-4)
    assert lr_at(9, cfg, 110) == pytest.approx(1e-3)
    assert lr_at(110, cfg, 110) == pytest.approx(1e-4)
    mid = [lr_at(s, cfg, 110) for s in range(10, 111)]
    assert all(a >= b for a, b in zip(mid, mid[1:]))


def test_lr_schedule_default_is_constant():
    from er.train.loop import lr_at
    cfg = TrainConfig(lr=2e-4)
    assert {lr_at(s, cfg, 50) for s in range(50)} == {2e-4}


def test_lr_schedule_warmup_counts_from_start_step():
    from er.train.loop import lr_at
    cfg = TrainConfig(lr=1e-3, warmup_steps=10, lr_min_ratio=0.1, start_step=100)
    assert lr_at(100, cfg, 300) == pytest.approx(1e-4)
    assert lr_at(109, cfg, 300) == pytest.approx(1e-3)


def test_lr_schedule_ends_at_max_steps():
    from er.train.loop import lr_at, schedule_steps
    cfg = TrainConfig(lr=1e-3, warmup_steps=10, lr_min_ratio=0.1, max_steps=200)
    assert schedule_steps(cfg, 9554) == 200
    assert lr_at(200, cfg, schedule_steps(cfg, 9554)) == pytest.approx(1e-4)
    assert schedule_steps(TrainConfig(), 500) == 500


class _Wrap(torch.nn.Module):
    """Wraps a model; `hook(call_index, loss)` may rewrite the loss of each micro-batch."""
    def __init__(self, inner, hook):
        super().__init__()
        self.inner, self.hook, self.calls = inner, hook, 0

    def loss(self, batch):
        out = self.hook(self.calls, self.inner.loss(batch)) if self.training else self.inner.loss(batch)
        if self.training:
            self.calls += 1
        return out


def _kinds(path):
    import json as _json
    return [_json.loads(x) for x in (path / "progress.jsonl").read_text().splitlines()]


def test_spike_guard_skips_huge_gradient(eight_examples, tok, tmp_path):
    inner = SinglePassModel(make_tiny_backbone())
    model = _Wrap(inner, lambda i, l: l * 1e5 if i == 12 else l)
    cfg = TrainConfig(lr=1e-3, batch_size=1, grad_accum=1, epochs=3, dtype="float32", device="cpu", log_every=1,
                      eval_every=1000, out_dir=str(tmp_path), spike_factor=5.0, guard_warmup=3)
    train(model, cfg, eight_examples, eight_examples[:2], tok)
    skips = [r for r in _kinds(tmp_path) if r["kind"] == "skip"]
    assert [r["step"] for r in skips] == [13]
    assert all(torch.isfinite(p).all() for p in inner.parameters())


def test_spike_guard_skips_nonfinite_loss(eight_examples, tok, tmp_path):
    inner = SinglePassModel(make_tiny_backbone())
    model = _Wrap(inner, lambda i, l: l * float("nan") if i == 5 else l)
    cfg = TrainConfig(lr=1e-3, batch_size=1, grad_accum=1, epochs=1, dtype="float32", device="cpu", log_every=1,
                      eval_every=1000, out_dir=str(tmp_path), spike_factor=5.0, guard_warmup=3)
    train(model, cfg, eight_examples, eight_examples[:2], tok)
    assert [r["step"] for r in _kinds(tmp_path) if r["kind"] == "skip"] == [6]
    assert all(torch.isfinite(p).all() for p in inner.parameters())


def test_rollback_restores_healthy_snapshot_then_gives_up(eight_examples, tok, tmp_path):
    inner = SinglePassModel(make_tiny_backbone())
    model = _Wrap(inner, lambda i, l: l + 50.0 if i >= 20 else l)  # loss jumps, gradients unchanged
    cfg = TrainConfig(lr=1e-3, batch_size=1, grad_accum=1, epochs=20, dtype="float32", device="cpu", log_every=1,
                      eval_every=1000, save_every=5, out_dir=str(tmp_path), rollback_factor=1.5,
                      rollback_min_steps=5, max_rollbacks=2, loss_ema=0.3)
    train(model, cfg, eight_examples, eight_examples[:2], tok)
    recs = _kinds(tmp_path)
    rb = [r for r in recs if r["kind"] == "rollback"]
    assert len(rb) == 2 and [r["lr_scale"] for r in rb] == [0.5, 0.25]
    assert all(r["restored_step"] <= 20 for r in rb)
    assert recs[-1]["kind"] == "diverged"
    snap = torch.load(tmp_path / "resume.pt", weights_only=False)
    assert snap["step"] <= 20 and not snap.get("finished")


def test_rollback_quiet_on_healthy_run(eight_examples, tok, tmp_path):
    cfg = TrainConfig(lr=1e-3, batch_size=1, grad_accum=1, epochs=4, dtype="float32", device="cpu", log_every=1,
                      eval_every=1000, save_every=5, out_dir=str(tmp_path), rollback_factor=1.5,
                      rollback_min_steps=5, spike_factor=5.0, guard_warmup=3)
    train(SinglePassModel(make_tiny_backbone()), cfg, eight_examples, eight_examples[:2], tok)
    kinds = [r["kind"] for r in _kinds(tmp_path)]
    assert "rollback" not in kinds and kinds[-1] == "done"


def test_start_step_continues_data_position(eight_examples, tok, tmp_path):
    first = SinglePassModel(make_tiny_backbone())
    base = dict(lr=1e-3, batch_size=1, grad_accum=1, epochs=1, dtype="float32", device="cpu", log_every=1,
                eval_every=1000)
    train(first, TrainConfig(out_dir=str(tmp_path / "a"), **base), eight_examples, eight_examples, tok)
    m = SinglePassModel(make_tiny_backbone())
    train(m, TrainConfig(out_dir=str(tmp_path / "b"), init_from=str(tmp_path / "a"), start_step=5, **base),
          eight_examples, eight_examples, tok)
    steps = [r["step"] for r in _kinds(tmp_path / "b") if r["kind"] == "train"]
    assert steps == [6, 7, 8]


def test_race_loss_reports_parts(tiny_backbone, tok, eight_examples):
    m = _race(tiny_backbone)
    loss = m.loss(collate(eight_examples, tok))
    p = m.last_parts
    assert set(p) >= {"ce", "commit", "kl"}
    assert loss.item() == pytest.approx(p["ce"] + m.lam * p["commit"] + m.beta * p["kl"], rel=1e-4)


def test_train_logs_loss_parts_and_lr(eight_examples, tok, tmp_path):
    cfg = TrainConfig(lr=1e-3, batch_size=4, grad_accum=1, epochs=1, dtype="float32", device="cpu", log_every=1,
                      eval_every=1000, out_dir=str(tmp_path))
    train(_race(make_tiny_backbone()), cfg, eight_examples, eight_examples[:2], tok)
    r = next(r for r in _kinds(tmp_path) if r["kind"] == "train")
    assert {"lr", "grad_norm", "parts"} <= set(r) and "ce" in r["parts"]
