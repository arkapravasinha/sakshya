from er.data.mixture import save_jsonl
from er.train.run import build_model, run
from tests.conftest import TINY


def test_run_trains_tiny_baseline_end_to_end(tmp_path, eight_examples):
    save_jsonl(eight_examples, tmp_path / "train.jsonl")
    save_jsonl(eight_examples, tmp_path / "val.jsonl")
    out = run(["--model", "baseline", "--data", str(tmp_path), "--out", str(tmp_path / "ck"), "--epochs", "1",
               "--device", "cpu", "--dtype", "float32"], config_override=TINY)
    assert (out / "trainable.pt").exists()
    assert '"trained_on": [\n    "train"' in (out / "config.json").read_text()


def test_build_model_baseline():
    m = build_model("baseline", config_override=TINY)
    assert hasattr(m, "loss")


def test_run_race_chunked_saves_flag(tmp_path, eight_examples):
    import json
    save_jsonl(eight_examples, tmp_path / "train.jsonl")
    save_jsonl(eight_examples, tmp_path / "val.jsonl")
    out = run(["--model", "race", "--chunked", "--data", str(tmp_path), "--out", str(tmp_path / "ck"),
               "--epochs", "1", "--device", "cpu", "--dtype", "float32"], config_override=TINY)
    assert json.loads((out / "config.json").read_text())["model_kw"] == {"chunked": True}


def test_model_kw_from_ckpt(tmp_path):
    import json
    from er.train.run import model_kw_from_ckpt
    assert model_kw_from_ckpt(None) == {}
    (tmp_path / "config.json").write_text(json.dumps({"lr": 1e-4}))
    assert model_kw_from_ckpt(str(tmp_path)) == {}          # old checkpoints: unchunked
    (tmp_path / "config.json").write_text(json.dumps({"model_kw": {"chunked": True}}))
    assert model_kw_from_ckpt(str(tmp_path)) == {"chunked": True}


def test_build_model_race_chunked():
    assert build_model("race", config_override=TINY, chunked=True).chunked
