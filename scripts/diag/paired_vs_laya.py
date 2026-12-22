"""Paired comparison (McNemar z) of Sakshya v4 vs Laya on the same questions, from saved *.preds.jsonl."""
import json, math, sys
from pathlib import Path

def load(p):
    return {(r["i"], r["qid"]): r["correct"] for r in map(json.loads, open(p))}

PAIRS = [  # (set, ours, Laya, label)
    ("test", "race-v4_zeroshot_raw_softmax_balanced", "laya_zeroshot_none_none", "zero-shot"),
    ("unseen", "race-v4_zeroshot_raw_softmax_balanced", "laya_zeroshot_none_none", "zero-shot"),
    ("td_test", "race-v4_zeroshot_raw_softmax_balanced", "laya_zeroshot_none_none", "zero-shot"),
    ("td_long_test", "race-v4_zeroshot_raw_softmax_balanced", "laya_zeroshot_none_none", "zero-shot"),
    ("td_defswap_test", "race-v4_zeroshot_raw_softmax_balanced", "laya_zeroshot_none_none", "zero-shot"),
    ("td_test", "race-v4_finetuned_raw_softmax_balanced", "laya_td_finetuned_none_none", "fine-tuned"),
    ("td_long_test", "race-v4_finetuned_raw_softmax_balanced", "laya_td_finetuned_none_none", "fine-tuned"),
    ("td_defswap_test", "race-v4_finetuned_raw_softmax_balanced", "laya_td_finetuned_none_none", "fine-tuned"),
]
rows = []
for s, a, b, lab in PAIRS:
    pa, pb = Path(f"results/{s}/{a}.preds.jsonl"), Path(f"results/{s}/{b}.preds.jsonl")
    if not pb.exists():  # older Laya runs kept no per-question file; the reruns (same scores) did
        pb = Path(f"results/{s}/{b.replace('laya_td_', 'laya_td-rerun_').replace('laya_zeroshot', 'laya-rerun_zeroshot')}.preds.jsonl")
    if not (pa.exists() and pb.exists()):
        print("missing", pa if not pa.exists() else pb, file=sys.stderr); continue
    A, B = load(pa), load(pb); keys = A.keys() & B.keys()
    n10 = sum(A[k] and not B[k] for k in keys); n01 = sum(B[k] and not A[k] for k in keys)
    z = (n10 - n01) / math.sqrt(n10 + n01) if n10 + n01 else 0.0
    acc_a = sum(A[k] for k in keys) / len(keys); acc_b = sum(B[k] for k in keys) / len(keys)
    rows.append(dict(set=s, track=lab, n=len(keys), ours=round(acc_a, 3), laya=round(acc_b, 3),
                     ours_only=n10, laya_only=n01, z=round(z, 1)))
    print(json.dumps(rows[-1]))
