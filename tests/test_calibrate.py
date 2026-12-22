import json


def test_calibrate_cli_writes_b0(tmp_path, monkeypatch):
    import eval.calibrate as cal
    monkeypatch.setattr(cal, "_load", lambda ckpt: ("net", "tok"))
    monkeypatch.setattr(cal, "load_jsonl", lambda p: ["ex"] * 10)
    seen = {}

    def fake(net, val, tok, baseline_ms_per_state):
        seen.update(n=len(val), ms=baseline_ms_per_state)
        return 4.0
    monkeypatch.setattr(cal, "calibrate_b0", fake)
    cal.main(["--ckpt", str(tmp_path), "--baseline_ms", "42", "--n", "5"])
    assert json.loads((tmp_path / "b0.json").read_text())["b0"] == 4.0
    assert seen == {"n": 5, "ms": 42.0}
