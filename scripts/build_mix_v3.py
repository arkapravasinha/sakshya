"""Training mix v3: new sentiment and spam sources plus a replay sample of the v2 mix -> data/processed_v3.

New-source rows whose text appears in any test set (test, unseen, td_*) are dropped."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from er.data.mixture import load_jsonl, save_jsonl
from er.data.sources import drop_overlap, load_source

NEW = {"sentiment3": 15000, "spam_detect": 8000, "telegram_spam": 8000}
REPLAY = 35000
P, OUT = Path("data/processed"), Path("data/processed_v3")
OUT.mkdir(exist_ok=True)
held = [e for f in ["test", "unseen", "td_test", "td_long_test", "td_defswap_test"] for e in load_jsonl(P / f"{f}.jsonl")]
rng = random.Random(0)
new = []
for name, n in NEW.items():
    rows = list(load_source(name, "train"))
    rng.shuffle(rows)
    kept = drop_overlap(rows, held)
    print(name, "rows", len(rows), "after overlap filter", len(kept), "using", min(n, len(kept)))
    new += kept[:n]
old = load_jsonl(P / "train.jsonl")
replay = rng.sample(old, REPLAY)
train = new + replay
rng.shuffle(train)
save_jsonl(train, OUT / "train.jsonl")
val = load_jsonl(P / "val.jsonl")
val_new = drop_overlap(list(load_source("sentiment3", "test", limit=600)) + list(load_source("spam_detect", "test", limit=400)), held)
save_jsonl(val + val_new, OUT / "val.jsonl")
print("train", len(train), "(new", len(new), "+ replay", len(replay), ") val", len(val) + len(val_new))
