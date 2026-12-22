"""Device selection: Apple GPU (MPS) when available, else CPU."""

import os

import torch


def pick_device(prefer: str | None = None) -> torch.device:
    """Return the training/inference device.

    Order: mps -> cpu. ``prefer="cpu"`` forces CPU. Always enables the MPS CPU
    fallback so ops MPS lacks run on CPU instead of crashing.
    """
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    if prefer == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
