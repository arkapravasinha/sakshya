"""Task 12: M1 gate report from result JSONs, plus the urgency curve.

uv run python -m eval.m1_report    # writes results/M1_gate.md and results/urgency_curve.png
"""

import json
import math
from pathlib import Path

GATE_METRICS = ("accuracy", "ece", "paraphrase_consistency", "anli_r3_accuracy")
LOWER_IS_BETTER = {"ece"}
TD_MAJORITY = 0.461


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def gate_verdict(race: dict, base: dict, race_ms: float | None = None, base_ms: float | None = None) -> dict:
    """Spec §9: race beats baseline on >= 2 of GATE_METRICS at <= baseline latency."""
    wins = []
    for m in GATE_METRICS:
        r, b = race.get(m), base.get(m)
        if not (_ok(r) and _ok(b)):
            continue
        if (r < b) if m in LOWER_IS_BETTER else (r > b):
            wins.append(m)
    rm = race_ms if race_ms is not None else race.get("median_ms")
    bm = base_ms if base_ms is not None else base.get("median_ms")
    latency_ok = _ok(rm) and _ok(bm) and rm <= bm
    return {"wins": wins, "latency_ok": bool(latency_ok), "race_ms": rm, "base_ms": bm,
            "passed": len(wins) >= 2 and bool(latency_ok)}


def sweep_points(set_dir: Path) -> list[tuple[float, float, float, float]]:
    """(urgency, accuracy, median_ms, mean_steps) for every numeric-urgency race result in set_dir, by urgency."""
    pts = []
    for f in Path(set_dir).glob("race_zeroshot_none_*.json"):
        if f.name.endswith(".preds.jsonl"):
            continue
        tag = f.stem.rsplit("_", 1)[-1]
        try:
            u = float(tag)
        except ValueError:
            continue
        r = json.loads(f.read_text())
        pts.append((u, r["accuracy"], r["median_ms"], r.get("mean_steps", math.nan)))
    return sorted(pts)


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _f(x, nd=3):
    return "—" if not _ok(x) else f"{x:.{nd}f}"


def main():
    res = Path("results")
    base = _load(res / "test/baseline_zeroshot_none_none.json")
    race = _load(res / "test/race_zeroshot_none_balanced.json")
    sb = _load(res / "speed_baseline_none_td_test.json")
    sr = _load(res / "speed_race_balanced_td_test.json")
    v = gate_verdict(race, base, sr and sr["median_ms"], sb and sb["median_ms"])
    lines = ["# M1 gate (Task 12)", "",
             f"**Verdict: {'PASS' if v['passed'] else 'FAIL'}** — race (`balanced`) wins {len(v['wins'])}/4 "
             f"gate metrics ({', '.join(v['wins']) or 'none'}); latency {_f(v['race_ms'], 1)} ms vs baseline "
             f"{_f(v['base_ms'], 1)} ms ({'ok' if v['latency_ok'] else 'SLOWER'}).", "",
             "Rule (spec §9): beat the baseline on ≥ 2 of {accuracy, ECE, paraphrase consistency, ANLI R3} on `test`, "
             "at ≤ baseline latency. Latency = `eval/speed.py` median ms/state on `td_test`, batch 1, clean GPU.", "",
             "## (a) Gate metrics on `test`", "", "| metric | race balanced | baseline | better |", "|---|---|---|---|"]
    for m in GATE_METRICS:
        lines.append(f"| {m} | {_f(race.get(m))} | {_f(base.get(m))} | {'race' if m in v['wins'] else 'baseline'} |")
    lines += ["", "## Urgency presets", "",
              "| set | preset | accuracy | ECE | mean steps | escalate | median ms |", "|---|---|---|---|---|---|---|"]
    for s in ("test", "td_test", "td_long_test", "td_defswap_test"):
        for u in ("careful", "balanced", "fast"):
            r = _load(res / s / f"race_zeroshot_none_{u}.json")
            if r:
                lines.append(f"| {s} | {u} | {_f(r['accuracy'])} | {_f(r['ece'])} | {_f(r.get('mean_steps'), 2)} | "
                             f"{_f(r.get('escalate_rate'))} | {_f(r['median_ms'], 1)} |")
    lines += ["", "## (b) Competitive check (reported, not gated)", "",
              f"| set | race balanced | baseline | Laya zero-shot | Laya fine-tuned | majority |", "|---|---|---|---|---|---|"]
    for s in ("td_test", "td_long_test", "td_defswap_test"):
        g = lambda n: (_load(res / s / n) or {}).get("accuracy")
        lines.append(f"| {s} | {_f(g('race_zeroshot_none_balanced.json'))} | {_f(g('baseline_zeroshot_none_none.json'))} | "
                     f"{_f(g('laya_zeroshot_none_none.json'))} | {_f(g('laya_td_finetuned_none_none.json'))} | "
                     f"{TD_MAJORITY if s == 'td_test' else '—'} |")
    speeds = [(u, _load(res / f"speed_race_{u}_td_test.json")) for u in ("careful", "balanced", "fast")]
    lines += ["", "## Speed (`td_test`, batch 1)", "", "| model | median ms | p90 ms | tokens/state |", "|---|---|---|---|"]
    if sb:
        lines.append(f"| baseline | {_f(sb['median_ms'], 1)} | {_f(sb['p90_ms'], 1)} | {_f(sb['mean_input_tokens'], 0)} |")
    for u, s in speeds:
        if s:
            lines.append(f"| race {u} | {_f(s['median_ms'], 1)} | {_f(s['p90_ms'], 1)} | {_f(s['mean_input_tokens'], 0)} |")
    pts = sweep_points(res / "td_test")
    if pts:
        lines += ["", "## Urgency sweep (`td_test`)", "", "| u | accuracy | median ms | mean steps |", "|---|---|---|---|"]
        lines += [f"| {u} | {_f(a)} | {_f(ms, 1)} | {_f(st, 2)} |" for u, a, ms, st in pts]
        _plot(pts, res, base_td=_load(res / "td_test/baseline_zeroshot_none_none.json"),
              laya_td=_load(res / "td_test/laya_zeroshot_none_none.json"))
        lines += ["", "![urgency curve](urgency_curve.png)"]
    (res / "M1_gate.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(v))


def _plot(pts, res: Path, base_td=None, laya_td=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([p[2] for p in pts], [p[1] for p in pts], "o-", label="race, u = 0 … 0.5")
    for u, a, ms, _ in pts:
        ax.annotate(f"{u:g}", (ms, a), fontsize=7, xytext=(3, 3), textcoords="offset points")
    for r, name, mk in ((base_td, "baseline", "s"), (laya_td, "Laya zero-shot", "^")):
        if r:
            ax.plot([r["median_ms"]], [r["accuracy"]], mk, label=name)
    ax.set_xlabel("median ms / state")
    ax.set_ylabel("td_test accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(res / "urgency_curve.png", dpi=150)


if __name__ == "__main__":
    main()
