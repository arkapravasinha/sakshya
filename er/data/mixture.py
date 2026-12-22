"""Build leak-free, family-balanced splits and store them as JSONL."""

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from er.data.schema import DecisionExample, Question
from er.data.sources import FAMILY, TRAINABLE


def _units(examples: list[DecisionExample]) -> list[list[DecisionExample]]:
    """Group examples that must stay in one split: linked by shared state or shared group_id (union-find)."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in examples:
        if e.group_id:
            parent[find(("s", e.state))] = find(("g", e.group_id))
        else:
            find(("s", e.state))
    units = defaultdict(list)
    for e in examples:
        units[find(("s", e.state))].append(e)
    return list(units.values())


def _take(units: list[list[DecisionExample]], n: int) -> tuple[list[DecisionExample], list[list[DecisionExample]]]:
    got, i = [], 0
    while i < len(units) and len(got) < n:
        got.extend(units[i])
        i += 1
    return got, units[i:]


def _family(source: str) -> str:
    base = source.removesuffix("_long").removesuffix("_defswap")
    return FAMILY.get(base, base)


def _trainable(source: str) -> bool:
    return TRAINABLE.get(source, True)


def build_splits(sources: dict[str, Iterable[DecisionExample]], seed: int, train_cap: int = 300_000,
                 val_n: int = 5_000, calib_n: int = 5_000, test_n: int = 10_000,
                 exclude_families: set[str] = frozenset({"typed_decisions"})) -> dict[str, list[DecisionExample]]:
    rng = random.Random(seed)
    by_family: dict[str, list[DecisionExample]] = defaultdict(list)
    eval_only: dict[str, list[DecisionExample]] = defaultdict(list)
    for name, exs in sources.items():
        fam = _family(name)
        if fam in exclude_families:
            continue
        (by_family if _trainable(name) else eval_only)[fam].extend(exs)

    n_fams = len(by_family) + len(eval_only)
    out = {"train": [], "val": [], "calib": [], "test": []}
    pools: dict[str, list[DecisionExample]] = {}
    for fam in sorted(by_family):
        units = _units(by_family[fam])
        rng.shuffle(units)
        v, units = _take(units, val_n // max(len(by_family), 1))
        c, units = _take(units, calib_n // max(len(by_family), 1))
        t, units = _take(units, test_n // max(n_fams, 1))
        out["val"] += v
        out["calib"] += c
        out["test"] += t
        pools[fam] = [e for u in units for e in u]
    for fam in sorted(eval_only):
        units = _units(eval_only[fam])
        rng.shuffle(units)
        t, _ = _take(units, test_n // max(n_fams, 1))
        out["test"] += t

    # Equal share per family; leftover quota flows to families that still have data.
    remaining = train_cap
    active = [f for f in sorted(pools) if pools[f]]
    while remaining > 0 and active:
        quota = max(remaining // len(active), 1)
        for fam in list(active):
            take = pools[fam][:min(quota, remaining)]
            pools[fam] = pools[fam][len(take):]
            out["train"] += take
            remaining -= len(take)
            if not pools[fam]:
                active.remove(fam)
            if remaining == 0:
                break
    for name, exs in out.items():
        rng.shuffle(exs)
        for e in exs:
            e.split = name
    return out


def save_jsonl(examples: Iterable[DecisionExample], path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for e in examples:
            f.write(json.dumps(asdict(e)) + "\n")


def load_jsonl(path) -> list[DecisionExample]:
    path = Path(path)
    out = []
    with path.open() as f:
        for line in f:
            d = json.loads(line)
            d["questions"] = [Question(**q) for q in d["questions"]]
            d["split"] = path.stem
            out.append(DecisionExample(**d))
    return out


# Per-source row limits for the real build (keeps disk and time bounded).
LIMITS = {"civil_comments": 60_000, "mnli": 80_000, "paws": 50_000}
TRAIN_SOURCES = ["boolq", "mnli", "paws", "arc_challenge", "commonsense_qa", "hellaswag", "clinc150", "banking77", "massive", "civil_comments"]
EVAL_SOURCES = ["anli_r1", "anli_r2", "anli_r3", "piqa", "sst2", "toxic_chat"]


def build_td(out: Path, seed: int):
    """Write typed-decisions train/test plus the long-input and definition-swap test sets."""
    from transformers import AutoTokenizer

    from er.data.sources import load_source
    from er.data.synth import make_definition_swaps, make_long_states

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    td_train = list(load_source("typed_decisions", "train"))
    td_test = list(load_source("typed_decisions", "test"))
    save_jsonl(td_train, out / "td_train.jsonl")
    save_jsonl(td_test, out / "td_test.jsonl")
    save_jsonl(make_long_states(td_test, (1000, 4000), tok, seed), out / "td_long_test.jsonl")
    save_jsonl(make_definition_swaps(td_test, seed), out / "td_defswap_test.jsonl")
    return td_train, td_test


def main(argv=None):
    from er.data.sources import load_source
    from er.data.synth import make_counting, make_paraphrase_groups

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_cap", type=int, default=300_000)
    ap.add_argument("--td_only", action="store_true")
    ap.add_argument("--unseen_only", action="store_true", help="write unseen.jsonl (held-out sets) only")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.unseen_only:
        from er.data.sources import UNSEEN_SOURCES
        exs = []
        for name in UNSEEN_SOURCES:
            got = list(load_source(name, "test"))
            if name == "sms_spam" and len(got) > 1000:
                got = random.Random(args.seed).sample(got, 1000)
            print(f"{name:14s} {len(got)}")
            exs += got
        save_jsonl(exs, out / "unseen.jsonl")
        return
    if args.td_only:
        td_train, td_test = build_td(out, args.seed)
        print(f"td_train {len(td_train)}  td_test {len(td_test)}")
        return

    sources: dict[str, list[DecisionExample]] = {}
    for name in TRAIN_SOURCES:
        sources[name] = list(load_source(name, "train", LIMITS.get(name, 200_000)))
    for name in EVAL_SOURCES:
        try:
            sources[name] = list(load_source(name, "test"))
        except Exception as err:  # noqa: BLE001 - a missing eval source must not block the build
            print(f"skip eval source {name}: {err}")
    sources["synth_count"] = make_counting(40_000, args.seed)
    rng = random.Random(args.seed)
    for name in ("boolq", "mnli"):
        base = rng.sample(sources[name], min(5_000, len(sources[name])))
        base_ids = {id(e) for e in base}
        sources[name] = [e for e in sources[name] if id(e) not in base_ids] + make_paraphrase_groups(base, 4, args.seed)

    splits = build_splits(sources, args.seed, train_cap=args.train_cap)
    for name, exs in splits.items():
        save_jsonl(exs, out / f"{name}.jsonl")

    td_train, td_test = build_td(out, args.seed)

    print("split      family          n")
    for name, exs in splits.items():
        counts = defaultdict(int)
        for e in exs:
            counts[_family(e.source)] += 1
        for fam, n in sorted(counts.items()):
            print(f"{name:10s} {fam:15s} {n}")
    print(f"td_train {len(td_train)}  td_test {len(td_test)}")


if __name__ == "__main__":
    main()
