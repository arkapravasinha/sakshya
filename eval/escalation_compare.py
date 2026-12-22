"""Matched-escalation comparison (plan Task 17).

uv run python -m eval.escalation_compare --race results/td_test/race-v4_finetuned_raw_softmax_balanced.preds.jsonl \
    --ref results/td_test/baseline_finetuned_none_none.preds.jsonl results/td_test/laya_td_finetuned_none_none.preds.jsonl \
    --out results/escalation_td_test
"""

import argparse
import json
from pathlib import Path

import numpy as np

from er.eval.escalation import compare, rate_curve


def _load(path: str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def _name(path: str) -> str:
    return Path(path).name.split(".")[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--race", required=True)
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="output stem; writes <out>.json and <out>.png")
    a = ap.parse_args(argv)
    race = _load(a.race)
    report = {_name(r): compare(race, _load(r)) for r in a.ref}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for c, (name, recs) in zip(colors, [(_name(a.race), race)] + [(_name(r), _load(r)) for r in a.ref]):
        pts = rate_curve(np.array([x["correct"] for x in recs]), np.array([x["confidence"] for x in recs]))
        ax.plot(*zip(*pts), color=c, lw=2, marker="o", ms=4, label=name)
    rr = report[next(iter(report))]["race"]
    ax.plot([rr["escalate_rate"]], [rr["automated_error"]], marker="*", ms=14, color=colors[0], ls="none",
            label="race (own escalate rule)")
    ax.set_xlabel("share of cases sent to a human")
    ax.set_ylabel("error rate on automated cases")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ececec")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=150)
    for name, r in report.items():
        print(f"{name}: race auto-error {r['race']['automated_error']:.4f} vs {r['ref']['automated_error']:.4f} "
              f"at rate {r['race']['escalate_rate']:.3f}; diff CI {r['automated_error_diff']}")


if __name__ == "__main__":
    main()
