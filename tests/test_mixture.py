from collections import Counter

from er.data.mixture import build_splits, load_jsonl, save_jsonl
from er.data.schema import DecisionExample, Question
from er.data.sources import FAMILY


def fake(source, n, group_every=0):
    out = []
    for i in range(n):
        ex = DecisionExample(f"{source} state {i}", [Question("q", "Is it?", "boolean", ["yes", "no"], None, i % 2)], source)
        out.append(ex)
        if group_every and i % group_every == 0:
            ex.group_id = f"{source}-g{i}"
            twin = DecisionExample(ex.state, [Question("q", "Answer this: Is it?", "boolean", ["yes", "no"], None, i % 2)],
                                   source, group_id=ex.group_id)
            out.append(twin)
    return out


SOURCES = {"boolq": fake("boolq", 300, group_every=5), "mnli": fake("mnli", 300), "clinc150": fake("clinc150", 300),
           "sst2": fake("sst2", 100)}


def splits(**kw):
    args = dict(seed=0, train_cap=100, val_n=15, calib_n=15, test_n=30)
    args.update(kw)
    return build_splits({k: list(v) for k, v in SOURCES.items()}, **args)


def test_splits_disjoint_by_state_and_group():
    s = splits()
    seen_state, seen_group = {}, {}
    for name, exs in s.items():
        for e in exs:
            assert seen_state.setdefault(e.state, name) == name
            if e.group_id:
                assert seen_group.setdefault(e.group_id, name) == name


def test_train_cap_respected():
    assert len(splits()["train"]) == 100


def test_family_balance():
    train = splits()["train"]
    fams = Counter(FAMILY[e.source] for e in train)
    assert len(fams) == 3
    for c in fams.values():
        assert abs(c / len(train) - 1 / 3) <= 0.05


def test_eval_only_sources_never_in_train_val_calib():
    s = splits()
    for name in ("train", "val", "calib"):
        assert all(e.source != "sst2" for e in s[name])
    assert any(e.source == "sst2" for e in s["test"])


def test_typed_decisions_never_in_zero_shot_mix():
    s = build_splits({"typed_decisions": fake("typed_decisions", 50), "boolq": fake("boolq", 50)},
                     seed=0, train_cap=20, val_n=5, calib_n=5, test_n=5)
    assert all(e.source != "typed_decisions" for split in s.values() for e in split)


def test_split_field_set():
    for name, exs in splits().items():
        assert all(e.split == name for e in exs)


def test_jsonl_roundtrip_sets_split(tmp_path):
    exs = fake("boolq", 5, group_every=2)
    p = tmp_path / "val.jsonl"
    save_jsonl(exs, p)
    back = load_jsonl(p)
    assert [e.state for e in back] == [e.state for e in exs]
    assert back[0].questions[0] == exs[0].questions[0]
    assert all(e.split == "val" for e in back)


def test_ungrouped_question_on_grouped_state_stays_with_group():
    from er.data.mixture import _units
    a = DecisionExample("passage", [Question("q", "A?", "boolean", ["yes", "no"], None, 0)], "boolq", group_id="g1")
    b = DecisionExample("passage", [Question("q", "B?", "boolean", ["yes", "no"], None, 0)], "boolq")
    c = DecisionExample("other", [Question("q", "A again", "boolean", ["yes", "no"], None, 0)], "boolq", group_id="g1")
    assert len(_units([a, b, c])) == 1
