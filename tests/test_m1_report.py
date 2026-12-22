import json

import pytest

from eval.m1_report import gate_verdict, sweep_points


def _r(acc, ece, cons, anli, ms):
    return {"accuracy": acc, "ece": ece, "paraphrase_consistency": cons, "anli_r3_accuracy": anli, "median_ms": ms}


def test_gate_passes_with_two_wins_at_lower_latency():
    v = gate_verdict(_r(0.82, 0.04, 0.95, 0.30, 80), _r(0.80, 0.05, 0.96, 0.34, 90))
    assert v["wins"] == ["accuracy", "ece"] and v["latency_ok"] and v["passed"]


def test_gate_fails_with_one_win():
    v = gate_verdict(_r(0.82, 0.06, 0.95, 0.30, 80), _r(0.80, 0.05, 0.96, 0.34, 90))
    assert v["wins"] == ["accuracy"] and not v["passed"]


def test_gate_fails_when_slower_than_baseline():
    v = gate_verdict(_r(0.9, 0.01, 0.99, 0.5, 100), _r(0.80, 0.05, 0.96, 0.34, 90))
    assert len(v["wins"]) == 4 and not v["latency_ok"] and not v["passed"]


def test_gate_ignores_nan_metric():
    v = gate_verdict(_r(0.82, 0.04, float("nan"), 0.30, 80), _r(0.80, 0.05, 0.96, 0.34, 90))
    assert "paraphrase_consistency" not in v["wins"]


def test_sweep_points_sorted_by_urgency(tmp_path):
    for u, acc, ms in [("0.3", 0.4, 50), ("0.0", 0.5, 90), ("0.15", 0.45, 70)]:
        (tmp_path / f"race_zeroshot_none_{u}.json").write_text(json.dumps({"accuracy": acc, "median_ms": ms,
                                                                            "mean_steps": 2.0}))
    (tmp_path / "race_zeroshot_none_balanced.json").write_text(json.dumps({"accuracy": 1, "median_ms": 1}))
    pts = sweep_points(tmp_path)
    assert [p[0] for p in pts] == [0.0, 0.15, 0.3] and pts[0][1:3] == (0.5, 90)
