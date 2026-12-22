import json
import re
from pathlib import Path

import pytest

from er.data.schema import DecisionExample, Question, validate
from er.data.sources import CONVERTERS
from er.data.synth import (make_counting, make_definition_swaps, make_long_states, make_paraphrase_groups,
                           make_placeholder_names)

TD_ROW = json.loads((Path(__file__).parent / "fixtures" / "td_row.json").read_text())
TD_EXAMPLES = [CONVERTERS["typed_decisions"](TD_ROW)]
DEF_EXAMPLE = DecisionExample(
    "The run deleted a production table.",
    [Question("risk", "How risky?", "choice", ["low", "medium", "high"],
              ["safe actions", "routine writes", "destructive actions"], 2)],
    "t",
)


def count_target_in_text(ex: DecisionExample) -> int:
    instr = ex.questions[0].instructions
    m = re.search(r'"([^"]+)"', instr)
    if m:
        return len(re.findall(rf"\b{re.escape(m.group(1))}\b", ex.state))
    return sum(1 for line in ex.state.splitlines() if line.startswith("- "))


def test_counting_answer_matches_text():
    for ex in make_counting(200, seed=0):
        validate(ex)
        assert ex.questions[0].kind == "integer"
        assert ex.questions[0].answer == count_target_in_text(ex)


def test_counting_is_deterministic():
    assert make_counting(50, 1) == make_counting(50, 1)


def test_counting_log_uniform_spread():
    a = [e.questions[0].answer for e in make_counting(2000, 0)]
    assert 0.2 < sum(x <= 10 for x in a) / len(a) < 0.5 and max(a) > 500


def test_paraphrase_groups_share_answer_and_group():
    base = [DecisionExample("water", [Question("q", "Is water wet?", "boolean", ["yes", "no"], None, 0)], "t")]
    g = make_paraphrase_groups(base, k=4, seed=0)
    assert len(g) == 4 and len({e.group_id for e in g}) == 1 and g[0].group_id is not None
    assert len({e.questions[0].instructions for e in g}) == 4
    assert {e.questions[0].answer for e in g} == {0}


def test_long_states_hit_token_range_and_keep_answers(tok):
    out = make_long_states(TD_EXAMPLES, (1000, 4000), tok, seed=0)
    assert all(1000 <= len(tok(e.state).input_ids) <= 4000 for e in out)
    assert [[qq.answer for qq in e.questions] for e in out] == [[qq.answer for qq in e.questions] for e in TD_EXAMPLES]
    assert TD_EXAMPLES[0].state in out[0].state
    assert out[0].source.endswith("_long")


def test_definition_swap_moves_gold_with_definition():
    ex = make_definition_swaps([DEF_EXAMPLE], seed=0)[0]
    qq, orig = ex.questions[0], DEF_EXAMPLE.questions[0]
    assert qq.definitions[qq.answer] == orig.definitions[orig.answer]
    assert qq.options[qq.answer] != orig.options[orig.answer]
    assert all(d != orig.definitions[i] for i, d in enumerate(qq.definitions))  # derangement
    assert ex.source.endswith("_defswap")
    validate(ex)


def test_definition_swap_moves_soft_labels():
    ex = make_definition_swaps(TD_EXAMPLES, seed=0)[0]
    for new, old in zip(ex.questions, TD_EXAMPLES[0].questions):
        for i, d in enumerate(new.definitions):
            assert new.soft[i] == pytest.approx(old.soft[old.definitions.index(d)])


def test_placeholder_names_keep_gold_on_its_definition():
    for new_ex, old_ex in zip(make_placeholder_names(TD_EXAMPLES, seed=0), TD_EXAMPLES):
        for new, old in zip(new_ex.questions, old_ex.questions):
            if old.definitions is None:
                assert new.options == old.options
                continue
            assert new.definitions[new.answer] == old.definitions[old.answer]
            assert set(new.definitions) == set(old.definitions)
            assert all(re.fullmatch(r"option_[a-z]+", o) for o in new.options)
            if old.soft is not None:
                for i, d in enumerate(new.definitions):
                    assert new.soft[i] == pytest.approx(old.soft[old.definitions.index(d)])
        validate(new_ex)
        assert new_ex.source.endswith("_placeholder")


def test_placeholder_names_skip_examples_without_definitions():
    plain = DecisionExample("s", [Question("q", "?", "choice", ["a", "b"], None, 1)], "x")
    assert make_placeholder_names([plain], seed=0) == []


def test_placeholder_names_cover_32_options():
    defs = [f"meaning {i}" for i in range(32)]
    ex = DecisionExample("s", [Question("q", "?", "choice", [f"o{i}" for i in range(32)], defs, 31)], "x")
    names = make_placeholder_names([ex], seed=0)[0].questions[0].options
    assert len(set(names)) == 32


def test_add_definitions_fills_missing_definitions_by_source():
    from er.data.synth import add_definitions
    ex = DecisionExample("buy now!!", [Question("spam", "Is this spam?", "boolean", ["yes", "no"], None, 0)], "spam_detect")
    out = add_definitions([ex, DecisionExample("x", ex.questions, "other")], {"spam_detect": ["unsolicited", "wanted"]})
    assert len(out) == 1 and out[0].questions[0].definitions == ["unsolicited", "wanted"]
    assert ex.questions[0].definitions is None  # input untouched


def test_distractor_long_buries_state_among_other_states_and_keeps_answer(tok):
    from er.data.synth import make_distractor_long
    pool = [DecisionExample(f"filler state number {i} " * 20, [], "p") for i in range(200)]
    out = make_distractor_long(TD_EXAMPLES[:3], pool, (1000, 4000), tok, seed=0)
    for a, b in zip(TD_EXAMPLES[:3], out):
        n = len(tok(b.state).input_ids)
        assert 1000 <= n <= 4000 and a.state in b.state and "filler state" in b.state
        assert [q.answer for q in a.questions] == [q.answer for q in b.questions]
        assert "Unrelated log excerpt" not in b.state and b.source.endswith("_distract")
