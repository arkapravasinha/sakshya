import numpy as np
import pytest

from er.eval.escalation import aurc, compare, match_threshold, paired_bootstrap, selective_metrics


def test_match_threshold_hits_exact_rate_and_picks_lowest():
    conf = np.array([0.9, 0.2, 0.8, 0.1, 0.5, 0.95, 0.3, 0.7, 0.6, 0.4])
    esc = match_threshold(conf, 0.3)
    assert esc.sum() == 3 and set(np.flatnonzero(esc)) == {1, 3, 6}


def test_match_threshold_ties_are_stable():
    esc = match_threshold(np.array([0.5, 0.5, 0.5, 0.9]), 0.5)
    assert np.flatnonzero(esc).tolist() == [0, 1]


def test_selective_metrics_hand_case():
    correct = np.array([1, 1, 0, 0, 1, 0])
    esc = np.array([False, False, False, True, True, True])
    m = selective_metrics(correct, esc)
    assert m["escalate_rate"] == 0.5
    assert m["automated_error"] == pytest.approx(1 / 3) and m["automated_accuracy"] == pytest.approx(2 / 3)
    assert m["escalate_precision"] == pytest.approx(2 / 3)


def test_aurc_rewards_good_ranking():
    correct = np.array([1, 1, 1, 0, 0])
    good = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert aurc(correct, good) < aurc(correct, good[::-1].copy())
    assert aurc(np.ones(5), good) == 0.0


def test_paired_bootstrap_covers_constant_shift():
    rng = np.random.default_rng(0)
    a = rng.random(500)
    d, lo, hi = paired_bootstrap(a + 0.1, a)
    assert d == pytest.approx(0.1) and lo <= 0.1 <= hi and lo > 0


def recs(rows):
    return [dict(i=i, qid=q, correct=c, confidence=p, escalate=e) for i, q, c, p, e in rows]


def test_compare_matches_reference_rate_and_aligns():
    race = recs([(0, "a", 1, .9, False), (1, "a", 0, .5, True), (2, "a", 1, .8, False), (3, "a", 1, .7, False)])
    ref = recs([(3, "a", 1, .9, None), (2, "a", 0, .3, None), (1, "a", 1, .8, None), (0, "a", 1, .6, None)])
    r = compare(race, ref)
    assert r["race"]["escalate_rate"] == r["ref"]["escalate_rate"] == 0.25
    assert r["race"]["automated_error"] == 0.0 and r["ref"]["automated_error"] == 0.0
    assert r["ref"]["escalate_precision"] == 1.0 and r["n"] == 4
    assert {"automated_error_diff", "escalate_precision_diff", "aurc"} <= set(r)


def test_compare_rejects_mismatched_items():
    with pytest.raises(ValueError):
        compare(recs([(0, "a", 1, .9, False)]), recs([(1, "a", 1, .9, None)]))


def test_cli_writes_report_and_curve(tmp_path):
    import json
    from eval.escalation_compare import main
    rng = np.random.default_rng(0)
    def dump(name, esc):
        p = tmp_path / f"{name}.preds.jsonl"
        p.write_text("".join(json.dumps({"i": i, "qid": "q", "correct": int(rng.random() < .7),
                                         "confidence": float(rng.random()), "escalate": e}) + "\n"
                             for i, e in enumerate(esc)))
        return str(p)
    race = dump("race", [bool(i % 5 == 0) for i in range(100)])
    ref = dump("base", [None] * 100)
    main(["--race", race, "--ref", ref, "--out", str(tmp_path / "esc")])
    rep = json.loads((tmp_path / "esc.json").read_text())
    assert rep["base"]["race"]["escalate_rate"] == pytest.approx(0.2) and rep["base"]["n"] == 100
    assert (tmp_path / "esc.png").exists()
