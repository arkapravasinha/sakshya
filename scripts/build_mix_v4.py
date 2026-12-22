"""Training mix v4 -> data/processed_v4, plus a long-input td fine-tune file data/td_ft/td_train_aug_long.jsonl.

Adds to a replay of the v3 mix: general examples given definitions, definition-swapped and placeholder-named
copies of them (zero-shot definition reading), and examples buried among other training states (long inputs).
typed-decisions stays out of the zero-shot mix."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoTokenizer

from er.data.mixture import load_jsonl, save_jsonl
from er.data.schema import validate
from er.data.synth import (GENERAL_DEFS, add_definitions, make_definition_swaps, make_distractor_long,
                           make_placeholder_names)

rng = random.Random(0)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
V3, OUT = Path("data/processed_v3"), Path("data/processed_v4")
OUT.mkdir(exist_ok=True)
train = load_jsonl(V3 / "train.jsonl")
rng.shuffle(train)
with_defs = add_definitions(train, GENERAL_DEFS)[:10000] + [e for e in train if e.source == "mnli"][:2000]
half = len(with_defs) // 2
swapped = make_definition_swaps(with_defs[:half], seed=1)
placeholder = make_placeholder_names(with_defs[half:], seed=2)
pool = [e for e in train if len(e.state) < 3000]
long_src = [e for e in train if e.source != "synth_count"][:5000]
long = make_distractor_long(long_src, pool, (1000, 4000), tok, seed=3)
replay = train[:30000]
mix = with_defs + swapped + placeholder + long + replay
for e in mix:
    validate(e)
rng.shuffle(mix)
save_jsonl(mix, OUT / "train.jsonl")
save_jsonl(load_jsonl(V3 / "val.jsonl"), OUT / "val.jsonl")
print("v4 train", len(mix), dict(defs=len(with_defs), swapped=len(swapped), placeholder=len(placeholder),
                                 long=len(long), replay=len(replay)))

TD = Path("data/td_ft")
td_aug = load_jsonl(TD / "td_train_aug.jsonl")
td_long = make_distractor_long(load_jsonl(TD / "td_train.jsonl"), pool, (1000, 4000), tok, seed=4)
save_jsonl(td_aug + td_long, TD / "td_train_aug_long.jsonl")
print("td train", len(td_aug), "+ long", len(td_long))
