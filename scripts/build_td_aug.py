"""td_train plus a definition-swapped copy and a placeholder-named copy -> data/td_ft/td_train_aug.jsonl."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from er.data.mixture import load_jsonl, save_jsonl
from er.data.synth import make_definition_swaps, make_placeholder_names

D = Path("data/td_ft")
base = load_jsonl(D / "td_train.jsonl")
aug = base + make_definition_swaps(base, seed=1) + make_placeholder_names(base, seed=2)
save_jsonl(aug, D / "td_train_aug.jsonl")
print(len(base), "->", len(aug))
