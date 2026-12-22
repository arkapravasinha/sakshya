import json

import torch

from er.model.confidence import ConfidenceHead
from sakshya.release import export, read_conf_head, read_state


def _fake_ckpt(d):
    torch.manual_seed(0)
    state = {"cell.mem": torch.randn(8, 4), "backbone.x.lora_A.default.weight": torch.randn(2, 3)}
    torch.save(state, d / "trainable.pt")
    torch.save({"n_features": 5, "hidden": 7, "state": ConfidenceHead(5, 7).state_dict()}, d / "conf_head.pt")
    (d / "b0.json").write_text(json.dumps({"b0": 2.5}))
    (d / "config.json").write_text(json.dumps({"out_dir": "/Users/someone/ckpt", "init_from": "checkpoints/x",
                                               "trained_on": ["train"], "model_kw": {}, "lr": 1e-4}))
    torch.save({"optimizer": 1}, d / "resume.pt")
    return state


def test_export_writes_safetensors_and_no_pickles(tmp_path):
    src, out = tmp_path / "ck", tmp_path / "rel"
    src.mkdir()
    _fake_ckpt(src)
    export(src, out, name="sakshya-0.6b")
    assert sorted(p.name for p in out.iterdir()) == ["conf_head.safetensors", "config.json", "model.safetensors"]


def test_exported_weights_match_the_checkpoint(tmp_path):
    src, out = tmp_path / "ck", tmp_path / "rel"
    src.mkdir()
    state = _fake_ckpt(src)
    export(src, out, name="sakshya-0.6b")
    got, cfg = read_state(out)
    assert got.keys() == state.keys() and all(torch.equal(got[k], state[k]) for k in state)
    assert cfg["b0"] == 2.5 and cfg["name"] == "sakshya-0.6b" and cfg["base_model"] == "Qwen/Qwen3-0.6B"


def test_exported_config_holds_no_local_paths(tmp_path):
    src, out = tmp_path / "ck", tmp_path / "rel"
    src.mkdir()
    _fake_ckpt(src)
    export(src, out, name="sakshya-0.6b")
    text = (out / "config.json").read_text()
    assert "/Users/" not in text and "checkpoints/" not in text and "out_dir" not in text


def test_conf_head_roundtrips(tmp_path):
    src, out = tmp_path / "ck", tmp_path / "rel"
    src.mkdir()
    _fake_ckpt(src)
    export(src, out, name="sakshya-0.6b")
    head = read_conf_head(out)
    ref = torch.load(src / "conf_head.pt")["state"]
    assert all(torch.equal(head.state_dict()[k], ref[k]) for k in ref)
