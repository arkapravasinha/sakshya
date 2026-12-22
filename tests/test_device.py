import os

import torch

from er.device import pick_device


def test_pick_device_prefers_mps_when_available(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert pick_device().type == "mps"


def test_pick_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device().type == "cpu"


def test_pick_device_prefer_cpu_forces_cpu(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert pick_device(prefer="cpu").type == "cpu"


def test_pick_device_sets_mps_fallback_env():
    pick_device()
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
