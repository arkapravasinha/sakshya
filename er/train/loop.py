"""Training loop (AdamW over trainable params, grad accumulation, best-by-val checkpoint)."""

import argparse
import contextlib
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from er.device import pick_device
from er.train.collate import collate, group_batches


@dataclass
class TrainConfig:
    lr: float = 2e-4
    batch_size: int = 8
    grad_accum: int = 4
    epochs: int = 1
    max_len: int = 2048
    seed: int = 0
    out_dir: str = "checkpoints/run"
    log_every: int = 50
    dtype: str = "bfloat16"
    init_from: str | None = None
    device: str | None = None
    eval_every: int = 2000
    token_budget: int = 8192
    trained_on: list[str] = field(default_factory=list)
    model_kw: dict = field(default_factory=dict)  # architecture flags the loaders must rebuild (e.g. chunked)
    save_every: int = 200            # optimizer steps between resume snapshots
    max_steps: int | None = None     # stop early (leaves a resume snapshot)
    # --- stability (defaults keep the original constant-LR, unguarded behaviour) ---
    warmup_steps: int = 0            # linear warmup, counted from start_step
    lr_min_ratio: float = 1.0        # cosine decay to lr * lr_min_ratio at the last step; 1.0 = constant
    betas: tuple[float, float] = (0.9, 0.999)
    start_step: int = 0              # with init_from: continue at this optimizer step's data position
    spike_factor: float | None = None  # skip an update whose grad norm > spike_factor * EMA (or non-finite)
    guard_warmup: int = 50           # updates before the spike guard is armed
    rollback_factor: float | None = None  # loss EMA > factor * best EMA -> reload last healthy snapshot, halve LR
    rollback_min_steps: int = 200    # updates (since start / last rollback) before rollback can fire
    max_rollbacks: int = 3           # then stop with kind="diverged"
    loss_ema: float = 0.01           # EMA rate for the rollback loss tracker


def micro_batches(examples, tokenizer, max_len: int, budget: int):
    """Collate; split recursively until each padded batch fits the token budget.
    Returns (batch, weight) pairs; weights are each part's share of the examples and sum to 1."""
    n_total = len(examples)

    def rec(exs):
        b = collate(exs, tokenizer, max_len)
        if b.input_ids.numel() <= budget or len(exs) == 1:
            return [(b, len(exs) / n_total)]
        order = sorted(range(len(exs)), key=lambda i: b.attention_mask[i].sum().item())
        half = len(exs) // 2
        return rec([exs[i] for i in order[:half]]) + rec([exs[i] for i in order[half:]])

    return rec(examples)


def _autocast(device: torch.device, dtype: str):
    if dtype == "bfloat16" and device.type in ("mps", "cuda"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def trainable_state(model) -> dict:
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}


def load_checkpoint(model, path) -> dict:
    path = Path(path)
    state = torch.load(path / "trainable.pt", map_location="cpu")
    model.load_state_dict(state, strict=False)
    return json.loads((path / "config.json").read_text())


@torch.no_grad()
def evaluate_loss(model, examples, tokenizer, cfg: TrainConfig, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(examples), cfg.batch_size):
        for batch, _ in micro_batches(examples[i : i + cfg.batch_size], tokenizer, cfg.max_len, cfg.token_budget):
            with _autocast(device, cfg.dtype):
                total += model.loss(batch.to(device)).item() * len(batch.group_ids)
            n += len(batch.group_ids)
    model.train()
    return total / max(n, 1)


def _log(out: Path, **rec) -> None:
    with (out / "progress.jsonl").open("a") as f:
        f.write(json.dumps({"time": time.time(), **rec}) + "\n")


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def schedule_steps(cfg: TrainConfig, total_steps: int) -> int:
    """The step the LR schedule decays to: the run's end, which --max_steps may bring forward."""
    return min(total_steps, cfg.max_steps) if cfg.max_steps else total_steps


def lr_at(step: int, cfg: TrainConfig, total_steps: int) -> float:
    """LR for the update at 0-based optimizer step `step`: linear warmup from cfg.start_step, then cosine decay
    to lr * lr_min_ratio at total_steps. Defaults (no warmup, ratio 1.0) give a constant LR."""
    s = step - cfg.start_step
    if cfg.warmup_steps and s < cfg.warmup_steps:
        return cfg.lr * (s + 1) / cfg.warmup_steps
    if cfg.lr_min_ratio >= 1.0:
        return cfg.lr
    span = max(total_steps - cfg.start_step - cfg.warmup_steps, 1)
    prog = min(max((s - cfg.warmup_steps) / span, 0.0), 1.0)
    return cfg.lr * (cfg.lr_min_ratio + (1.0 - cfg.lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


_ROLLBACK_ABS = 0.1  # loss-EMA rise (absolute) also required before a rollback, so near-zero losses never trigger


def train(model, cfg: TrainConfig, train_ds, val_ds, tokenizer) -> Path:
    """Train; resumable: a snapshot (weights, optimizer, position, RNG, guard state) is kept in <out_dir>/resume.pt
    and a rerun with the same out_dir continues from it. Progress goes to <out_dir>/progress.jsonl.

    Stability (opt-in via cfg): LR warmup + cosine decay; a spike guard that skips updates with a non-finite loss
    or a grad norm far above its running average; and a rollback that, when the running train loss climbs well
    above its best, reloads the last healthy snapshot and halves the LR (snapshots are only written while healthy)."""
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    snap_path = out / "resume.pt"
    snap = torch.load(snap_path, map_location="cpu", weights_only=False) if snap_path.exists() else None
    if snap and snap.get("finished"):
        return out
    if cfg.init_from and not snap:
        load_checkpoint(model, cfg.init_from)
    if snap:
        model.load_state_dict(snap["model"], strict=False)
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, betas=tuple(cfg.betas))
    best, step, start_epoch, start_batch, elapsed0 = math.inf, 0, 0, 0, 0.0
    g = {"lr_scale": 1.0, "gn_ema": None, "n_ok": 0, "loss_ema": None, "best_ema": math.inf, "n_rb": 0,
         "since_rb": 0}
    n_batches = [len(group_batches(train_ds, cfg.batch_size, cfg.seed + e)) for e in range(cfg.epochs)]
    total_steps = sum(math.ceil(n / cfg.grad_accum) for n in n_batches)
    if snap:
        opt.load_state_dict(snap["opt"])
        best, step, elapsed0 = snap["best"], snap["step"], snap["elapsed"]
        start_epoch, start_batch = snap["epoch"], snap["batch"]
        torch.set_rng_state(snap["rng"])
        g.update(snap.get("guard", {}))
    elif cfg.init_from and cfg.start_step:
        step, start_batch = cfg.start_step, cfg.start_step * cfg.grad_accum
        while start_epoch < cfg.epochs and start_batch >= n_batches[start_epoch]:
            start_batch -= n_batches[start_epoch]
            start_epoch += 1

    _log(out, kind="start", pid=os.getpid(), step=step, total_steps=total_steps, epochs=cfg.epochs,
         n_train=len(train_ds), argv=sys.argv, cwd=os.getcwd(), config=asdict(cfg))
    if snap:
        _log(out, kind="resume", step=step, epoch=start_epoch, batch=start_batch)

    def maybe_save():
        nonlocal best
        val = evaluate_loss(model, val_ds, tokenizer, cfg, device)
        if val < best:
            best = val
            torch.save(trainable_state(model), out / "trainable.pt")
            (out / "config.json").write_text(json.dumps({**asdict(cfg), "best_val_loss": val}, indent=2))
        _log(out, kind="val", step=step, val=val, best=best)
        return val

    def healthy() -> bool:
        if not cfg.rollback_factor or g["loss_ema"] is None or g["best_ema"] == math.inf:
            return True
        return not (g["loss_ema"] > cfg.rollback_factor * g["best_ema"]
                    and g["loss_ema"] - g["best_ema"] > _ROLLBACK_ABS)

    def snapshot(epoch, batch, finished=False):
        if not finished and not healthy():
            _log(out, kind="snapshot_skipped", step=step, loss_ema=g["loss_ema"], best_ema=g["best_ema"])
            return
        _atomic_save({"model": trainable_state(model), "opt": opt.state_dict(), "step": step, "epoch": epoch,
                      "batch": batch, "best": best, "elapsed": elapsed0 + time.time() - t0,
                      "rng": torch.get_rng_state(), "finished": finished, "guard": dict(g)}, snap_path)

    def rollback() -> bool:
        """Reload the last healthy snapshot's weights + optimizer and halve the LR; False = give up."""
        if g["n_rb"] >= cfg.max_rollbacks or not snap_path.exists():
            _log(out, kind="diverged", step=step, loss_ema=g["loss_ema"], best_ema=g["best_ema"], n_rb=g["n_rb"])
            return False
        s = torch.load(snap_path, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"], strict=False)
        model.to(device).train()
        opt.load_state_dict(s["opt"])
        opt.zero_grad()
        g["lr_scale"] *= 0.5
        g["n_rb"] += 1
        g["since_rb"], g["loss_ema"] = 0, None
        g["gn_ema"] = s.get("guard", {}).get("gn_ema", g["gn_ema"])
        _log(out, kind="rollback", step=step, restored_step=s["step"], lr_scale=g["lr_scale"], n_rb=g["n_rb"])
        print(f"step {step} ROLLBACK to step {s['step']} lr_scale {g['lr_scale']}", flush=True)
        return True

    t0 = time.time()
    run_loss, run_n, run_gn, run_parts = 0.0, 0, 0.0, {}
    for epoch in range(start_epoch, cfg.epochs):
        batches = group_batches(train_ds, cfg.batch_size, cfg.seed + epoch)
        first = start_batch if epoch == start_epoch else 0
        opt.zero_grad()
        upd_loss, upd_parts = 0.0, {}
        for i in range(first, len(batches)):
            for batch, w in micro_batches(batches[i], tokenizer, cfg.max_len, cfg.token_budget):
                with _autocast(device, cfg.dtype):
                    loss = model.loss(batch.to(device)) * w / cfg.grad_accum
                loss.backward()
                upd_loss += loss.item()
                for k, v in (getattr(model, "last_parts", None) or {}).items():
                    upd_parts[k] = upd_parts.get(k, 0.0) + v * w / cfg.grad_accum
            if (i + 1) % cfg.grad_accum == 0 or i + 1 == len(batches):
                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                bad = not (math.isfinite(gn) and math.isfinite(upd_loss))
                spike = (cfg.spike_factor is not None and g["gn_ema"] is not None
                         and g["n_ok"] >= cfg.guard_warmup and gn > cfg.spike_factor * g["gn_ema"])
                if bad or spike:
                    opt.zero_grad()
                    step += 1
                    _log(out, kind="skip", step=step, grad_norm=gn if math.isfinite(gn) else None,
                         loss=upd_loss if math.isfinite(upd_loss) else None, gn_ema=g["gn_ema"])
                    print(f"step {step} SKIP grad_norm {gn:.3g} (ema {g['gn_ema']})", flush=True)
                else:
                    lr = lr_at(step, cfg, schedule_steps(cfg, total_steps)) * g["lr_scale"]
                    for pg in opt.param_groups:
                        pg["lr"] = lr
                    opt.step()
                    opt.zero_grad()
                    step += 1
                    g["n_ok"] += 1
                    g["since_rb"] += 1
                    g["gn_ema"] = gn if g["gn_ema"] is None else 0.9 * g["gn_ema"] + 0.1 * gn
                    a = cfg.loss_ema
                    g["loss_ema"] = upd_loss if g["loss_ema"] is None else (1 - a) * g["loss_ema"] + a * upd_loss
                    if g["since_rb"] >= cfg.rollback_min_steps:
                        g["best_ema"] = min(g["best_ema"], g["loss_ema"])
                    run_loss += upd_loss
                    run_gn += gn
                    run_n += 1
                    for k, v in upd_parts.items():
                        run_parts[k] = run_parts.get(k, 0.0) + v
                upd_loss, upd_parts = 0.0, {}
                if step % cfg.log_every == 0 and run_n:
                    el = elapsed0 + time.time() - t0
                    lr_now = lr_at(step, cfg, schedule_steps(cfg, total_steps)) * g["lr_scale"]
                    print(f"epoch {epoch} step {step} loss {run_loss / run_n:.4f} lr {lr_now:.2e} {el:.0f}s",
                          flush=True)
                    _log(out, kind="train", step=step, epoch=epoch, loss=run_loss / run_n, elapsed=el,
                         total_steps=total_steps, lr=lr_now, grad_norm=run_gn / run_n,
                         parts={k: v / run_n for k, v in run_parts.items()}, loss_ema=g["loss_ema"])
                    run_loss, run_n, run_gn, run_parts = 0.0, 0, 0.0, {}
                if (cfg.rollback_factor and g["since_rb"] >= cfg.rollback_min_steps and not healthy()
                        and not rollback()):
                    return out
                if step % cfg.eval_every == 0:
                    print(f"step {step} val {maybe_save():.4f}", flush=True)
                if step % cfg.save_every == 0 or (cfg.max_steps and step >= cfg.max_steps):
                    snapshot(epoch, i + 1)
                if cfg.max_steps and step >= cfg.max_steps:
                    _log(out, kind="stopped", step=step)
                    return out
        print(f"epoch {epoch} val {maybe_save():.4f}", flush=True)
        snapshot(epoch + 1, 0)
    snapshot(cfg.epochs, 0, finished=True)
    _log(out, kind="done", step=step, best=best)
    return out

def bench(steps: int = 10, batch_size: int = 8, seq_len: int = 512) -> float:
    """Tokens/s for forward+backward of the baseline on the real backbone."""
    from er.model.backbone import Backbone
    from er.model.baseline import SinglePassModel
    from er.train.collate import Batch

    device = pick_device()
    model = SinglePassModel(Backbone()).to(device).train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    ids = torch.randint(100, 10000, (batch_size, seq_len), device=device)
    batch = Batch(ids, torch.ones_like(ids), [[(10, 20), (30, 40)]] * batch_size,
                  torch.tensor([[0, 0]] * batch_size, device=device), [[None]] * batch_size,
                  torch.tensor([[1.0, 0.0]] * batch_size, device=device),
                  torch.ones(batch_size, 1, dtype=torch.bool, device=device),
                  [["boolean"]] * batch_size, [None] * batch_size, [[None]] * batch_size)
    for i in range(steps + 2):
        if i == 2:
            if device.type == "mps":
                torch.mps.synchronize()
            t0 = time.time()
        with _autocast(device, "bfloat16"):
            loss = model.loss(batch)
        loss.backward()
        opt.step()
        opt.zero_grad()
    if device.type == "mps":
        torch.mps.synchronize()
    return steps * batch_size * seq_len / (time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    if a.bench:
        print(f"tokens/s: {bench():.0f}")
