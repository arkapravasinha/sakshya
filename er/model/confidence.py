"""Second-order confidence ("metacognition"): a small head that reads the race trajectory and predicts
whether the decision is correct. Trained only on the calib split, with the race model frozen."""

import math

import torch
from torch import nn

KINDS = ("boolean", "choice", "score", "integer")
T_MAX = 8


def _margin(a: torch.Tensor) -> float:
    a = a[torch.isfinite(a)]
    if a.numel() < 2:
        return 0.0
    top = a.topk(2).values
    return float(top[0] - top[1])


def trajectory_features(A_q: torch.Tensor, steps: int, pooled: torch.Tensor, kind: str,
                        t_max: int = T_MAX) -> torch.Tensor:
    """[final margin | per-step margins padded to t_max with the last | entropy, conflict | steps/t_max |
    one-hot kind | pooled]."""
    A_q = A_q[:steps].float()
    margins = [_margin(A_q[t]) for t in range(A_q.shape[0])][:t_max]
    margins += [margins[-1]] * (t_max - len(margins))
    final = A_q[-1][torch.isfinite(A_q[-1])]
    p = final.softmax(-1)
    n = final.numel()
    ent = float(-(p * p.clamp_min(1e-12).log()).sum()) / math.log(n) if n > 1 else 0.0
    conflict = 0.5 * (1 - min(margins[-1] / 3.0, 1.0)) + 0.5 * ent
    onehot = [1.0 if kind == k else 0.0 for k in KINDS]
    head = torch.tensor([margins[-1], *margins, ent, conflict, steps / t_max, *onehot])
    return torch.cat([head, pooled.detach().float().cpu()])


class ConfidenceHead(nn.Module):
    def __init__(self, n_features: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(n_features), nn.Linear(n_features, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(f.float()).squeeze(-1))


def fit_head(X: torch.Tensor, y: torch.Tensor, epochs: int = 5, lr: float = 1e-3,
             batch_size: int = 64, seed: int = 0) -> ConfidenceHead:
    g = torch.Generator().manual_seed(seed)
    head = ConfidenceHead(X.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    bce = nn.BCELoss()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), batch_size):
            idx = perm[i:i + batch_size]
            loss = bce(head(X[idx]).clamp(1e-6, 1 - 1e-6), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head.eval()


def collect_features(model, examples, tokenizer, urgency="balanced", b0: float = 3.0, batch_size: int = 8):
    """Run the race on examples; return (features, correct) for every option question."""
    from er.infer.decide import race_trajectories
    X, y = [], []
    for i in range(0, len(examples), batch_size):
        chunk = examples[i:i + batch_size]
        for ex, (row, pooled) in zip(chunk, race_trajectories(model, chunk, tokenizer, urgency, b0)):
            for q, r in row.items():
                if r.is_int:
                    continue
                qq = ex.questions[q]
                X.append(trajectory_features(r.traj, r.steps, pooled, qq.kind))
                y.append(float(int(r.scores.argmax()) == qq.answer))
    return torch.stack(X), torch.tensor(y)


def train_confidence(race_model, calib, tokenizer, epochs: int = 5, **kw) -> ConfidenceHead:
    bad = {e.split for e in calib if e.split != "calib"}
    if bad:
        raise ValueError(f"confidence head trains on the calib split only; got splits {sorted(map(str, bad))}")
    X, y = collect_features(race_model, calib, tokenizer, **kw)
    return fit_head(X, y, epochs=epochs)


def save_head(head: ConfidenceHead, path) -> None:
    n = head.net[1].in_features
    torch.save({"n_features": n, "hidden": head.net[1].out_features, "state": head.state_dict()}, path)


def load_head(path) -> ConfidenceHead:
    d = torch.load(path, map_location="cpu")
    head = ConfidenceHead(d["n_features"], d["hidden"])
    head.load_state_dict(d["state"])
    return head.eval()


def main(argv=None):
    """uv run python -m er.model.confidence --ckpt checkpoints/race  (trains on data/processed/calib.jsonl)"""
    import argparse
    import json
    from pathlib import Path

    from er.data.mixture import load_jsonl
    from eval.calibrate import _load
    from eval.run_all import resolve_b0

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--epochs", type=int, default=5)
    a = ap.parse_args(argv)
    net, tok = _load(a.ckpt)
    calib = load_jsonl(Path(a.data) / "calib.jsonl")
    head = train_confidence(net, calib, tok, epochs=a.epochs, b0=resolve_b0(a.ckpt, None))
    save_head(head, Path(a.ckpt) / "conf_head.pt")
    print(json.dumps({"saved": str(Path(a.ckpt) / "conf_head.pt"), "n_calib": len(calib)}))


if __name__ == "__main__":
    main()
