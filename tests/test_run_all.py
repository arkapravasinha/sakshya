import numpy as np
import pytest

from er.data.schema import DecisionExample, Question
from er.eval.predict import Prediction
from eval.run_all import REPORTED, evaluate


def ex(source, answer, soft=None, group=None):
    return DecisionExample("s", [Question("q", "?", "choice", ["a", "b"], None, answer, soft)], source, group_id=group)


def test_evaluate_scores_card_metrics_and_families():
    exs = [ex("boolq", 0), ex("anli_r3", 1), ex("anli_r3", 0)]
    probs = [[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]]
    it = iter(probs)
    r = evaluate(exs, lambda e: Prediction({"q": np.array(next(it))}, 5.0, 10))
    assert r["accuracy"] == pytest.approx(2 / 3)
    assert r["anli_r3_accuracy"] == pytest.approx(0.5)
    assert r["family_accuracy"]["bool_qa"] == 1.0
    assert r["brier"] == pytest.approx(((0.01 + 0.01) + (0.04 + 0.04) + (0.49 + 0.49)) / 3)
    assert r["mean_input_tokens"] == 10


def test_evaluate_uses_soft_gold_for_kl():
    r = evaluate([ex("typed_decisions", 0, soft=[0.6, 0.4])], lambda e: Prediction({"q": np.array([0.6, 0.4])}, 1, 1))
    assert r["kl_from_gold"] == pytest.approx(0.0, abs=1e-9)


def test_evaluate_consistency_over_groups():
    exs = [ex("boolq", 0, group="g"), ex("boolq", 0, group="g")]
    it = iter([[0.9, 0.1], [0.1, 0.9]])
    r = evaluate(exs, lambda e: Prediction({"q": np.array(next(it))}, 1, 1))
    assert r["paraphrase_consistency"] == 0.0


def test_evaluate_integer_exact_match():
    e = DecisionExample("s", [Question("n", "How many?", "integer", [], None, 7)], "synth_count")
    r = evaluate([e], lambda x: Prediction({}, 1, 1, integers={"n": 7}))
    assert r["counting_exact_match"] == 1.0


def test_reported_rows_present():
    assert REPORTED["jev"]["accuracy"] == 0.727 and REPORTED["jev"]["kl_from_gold"] == 1.442
    assert REPORTED["laya_zero_shot"]["accuracy"] == 0.362


def test_resolve_b0_prefers_flag_then_ckpt_file(tmp_path):
    import json
    from eval.run_all import resolve_b0
    assert resolve_b0(None, None) == 3.0
    (tmp_path / "b0.json").write_text(json.dumps({"b0": 4.5}))
    assert resolve_b0(str(tmp_path), None) == 4.5
    assert resolve_b0(str(tmp_path), 2.0) == 2.0


def test_parse_urgency_accepts_presets_and_floats():
    from eval.run_all import parse_urgency
    assert parse_urgency(None) == "balanced" and parse_urgency("fast") == "fast"
    assert parse_urgency("0.25") == 0.25


def test_finetuned_track_requires_td_checkpoint(tmp_path):
    import json

    import pytest
    from eval.run_all import main
    with pytest.raises(SystemExit) as e:
        main(["--model", "race", "--track", "finetuned", "--set", "td_test"])
    assert e.value.code != 0
    (tmp_path / "config.json").write_text(json.dumps({"trained_on": ["train"]}))
    with pytest.raises(SystemExit) as e:
        main(["--model", "race", "--track", "finetuned", "--ckpt", str(tmp_path), "--set", "td_test"])
    assert "td_train" in str(e.value.code)


def test_evaluate_collects_per_question_records():
    import numpy as np
    from er.eval.predict import Prediction
    from eval.run_all import evaluate
    from tests.conftest import bq
    exs = [bq("s1", ["a", "b"], 0, qid="x"), bq("s2", ["a", "b"], 1, qid="x")]
    preds = iter([Prediction({"x": np.array([0.8, 0.2])}, 1.0, 5, steps={"x": 3}, escalate={"x": False}),
                  Prediction({"x": np.array([0.7, 0.3])}, 1.0, 5)])
    r = evaluate(exs, lambda ex: next(preds))
    assert r["_records"] == [
        {"i": 0, "qid": "x", "correct": 1, "confidence": 0.8, "escalate": False, "steps": 3},
        {"i": 1, "qid": "x", "correct": 0, "confidence": 0.7, "escalate": None, "steps": None}]


def test_no_mem_ablation_loads_checkpoint_trained_with_memory(tmp_path):
    import json as _json
    import torch
    from er.model.evidence_cell import EvidenceCell, EvidenceRaceModel
    from er.train.loop import trainable_state
    from eval.run_all import load_for_ablation
    from tests.conftest import make_tiny_backbone
    full = EvidenceRaceModel(make_tiny_backbone(), EvidenceCell(64, n_heads=4, n_mem=8))
    torch.save(trainable_state(full), tmp_path / "trainable.pt")
    (tmp_path / "config.json").write_text(_json.dumps({}))
    lesioned = EvidenceRaceModel(make_tiny_backbone(), EvidenceCell(64, n_heads=4, n_mem=0))
    load_for_ablation(lesioned, str(tmp_path), "no_mem")
    assert lesioned.cell.mem.shape[0] == 0
    k = "cell.evidence.weight"
    assert torch.equal(lesioned.state_dict()[k], full.state_dict()[k])


def test_make_predictor_passes_ckpt_model_kw(tmp_path, monkeypatch):
    import json
    import er.train.run as run_mod
    import eval.run_all as ra
    (tmp_path / "config.json").write_text(json.dumps({"model_kw": {"chunked": True}}))
    seen = {}

    class Stop(Exception):
        pass

    def fake_build(name, **kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(run_mod, "build_model", fake_build)
    import pytest
    with pytest.raises(Stop):
        ra.make_predictor("race", str(tmp_path), "balanced")
    assert seen.get("chunked") is True


def test_result_name_tag_keeps_runs_apart():
    from eval.run_all import result_name
    assert result_name("race", "zeroshot", "none", "balanced") == "race_zeroshot_none_balanced"
    assert result_name("race", "zeroshot", "none", "balanced", "chunk") == "race-chunk_zeroshot_none_balanced"
    assert result_name("baseline", "finetuned", "none", None) == "baseline_finetuned_none_none"


def test_finetuned_track_accepts_augmented_td_training_file():
    from eval.run_all import is_td_finetuned
    assert is_td_finetuned(["td_train"]) and is_td_finetuned(["td_train_aug"])
    assert not is_td_finetuned(["train"]) and not is_td_finetuned([])
