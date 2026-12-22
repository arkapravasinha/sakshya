import pytest

from er.data.schema import DecisionExample, Question, validate
from er.data.template import encode


def q(kind="choice", options=("yes", "no"), defs=None, answer=0, qid="q"):
    return Question(qid, "Is it?", kind, list(options), defs, answer)


def spans_text(tok, enc):
    return [tok.decode(enc.input_ids[s:e]).strip() for s, e in enc.option_spans]


def test_option_spans_cover_name_and_definition(tok):
    ex = DecisionExample("state", [q("boolean", ["true", "false"], ["it holds", "it does not"])], "t")
    enc = encode(ex, tok)
    assert spans_text(tok, enc) == ["(1) true", "(2) false"]
    prefix = tok.decode(enc.input_ids[:enc.prefix_len])
    assert "(1) true: it holds" in prefix and "(2) false: it does not" in prefix and "state" not in prefix


def test_option_spans_without_definitions(tok):
    ex = DecisionExample("Is the sky blue?", [q("boolean", ["yes", "no"])], "t")
    assert spans_text(tok, encode(ex, tok)) == ["(1) yes", "(2) no"]


def test_multi_question_qidx(tok):
    ex = DecisionExample("s", [q(qid="a"), q("choice", ["x", "y", "z"], qid="b")], "t")
    assert encode(ex, tok).option_qidx == [0, 0, 1, 1, 1]


def test_boolean_requires_two_options():
    with pytest.raises(ValueError, match="3"):
        validate(DecisionExample("s", [q("boolean", ["a", "b", "c"])], "t"))


@pytest.mark.parametrize("n", [1, 33])
def test_option_count_bounds(n):
    with pytest.raises(ValueError, match=str(n)):
        validate(DecisionExample("s", [q("choice", [f"o{i}" for i in range(n)])], "t"))


def test_soft_must_match_options_and_sum_to_one():
    bad = q()
    bad.soft = [0.5, 0.2]
    with pytest.raises(ValueError):
        validate(DecisionExample("s", [bad], "t"))


def test_definitions_length_must_match_options():
    with pytest.raises(ValueError):
        validate(DecisionExample("s", [q("choice", ["a", "b"], ["only one"])], "t"))


def test_long_state_truncated_questions_intact(tok):
    ex = DecisionExample("word " * 5000, [q("choice", ["alpha", "beta", "gamma"], answer=1)], "t")
    enc = encode(ex, tok, max_len=2048)
    assert len(enc.input_ids) <= 2048
    assert spans_text(tok, enc) == ["(1) alpha", "(2) beta", "(3) gamma"]


def test_duplicate_options_get_distinct_spans(tok):
    enc = encode(DecisionExample("s", [q("choice", ["yes", "yes", "no"], answer=2)], "t"), tok)
    assert len(set(enc.option_spans)) == 3


def test_integer_question_has_number_pos(tok):
    enc = encode(DecisionExample("s", [q("integer", [], answer=7)], "t"), tok)
    assert enc.option_spans == [] and enc.number_pos == [len(enc.input_ids) - 1]


def test_answer_index_out_of_range_rejected():
    with pytest.raises(ValueError):
        validate(DecisionExample("s", [q("choice", ["a", "b"], answer=5)], "t"))


def test_integer_answer_range():
    with pytest.raises(ValueError):
        validate(DecisionExample("s", [q("integer", [], answer=1001)], "t"))


def test_questions_too_long_raise(tok):
    big = q("choice", ["a " * 1500, "b " * 1500])
    with pytest.raises(ValueError):
        encode(DecisionExample("s", [big], "t"), tok, max_len=2048)


def test_question_prefix_is_shared_across_states(tok):
    qs = [q("choice", ["x", "y"], ["ex", "why"], qid="a"), q("integer", [], answer=3, qid="n")]
    e1, e2 = encode(DecisionExample("first state", qs, "t"), tok), encode(DecisionExample("other", qs, "t"), tok)
    assert e1.prefix_len == e2.prefix_len > 0
    assert e1.input_ids[:e1.prefix_len] == e2.input_ids[:e2.prefix_len]
    assert tok.decode(e1.input_ids[e1.prefix_len:]).lstrip().startswith("State:")


def test_option_and_number_positions_follow_the_state(tok):
    qs = [q("choice", ["x", "y"], qid="a"), q("integer", [], answer=3, qid="n")]
    enc = encode(DecisionExample("the state text", qs, "t"), tok)
    state_tok = tok.decode(enc.input_ids).index("the state text")
    after = len(tok(tok.decode(enc.input_ids)[:state_tok], add_special_tokens=False).input_ids)
    assert all(s >= after for s, _ in enc.option_spans) and enc.number_pos[1] >= after


def test_prefix_option_spans_inside_question_block(tok):
    ex = DecisionExample("the state", [q("boolean", ["true", "false"], ["it holds", "it does not"]),
                                       q("choice", ["x", "y", "z"], qid="b")], "t")
    enc = encode(ex, tok)
    assert len(enc.prefix_option_spans) == len(enc.option_spans) == 5
    texts = [tok.decode(enc.input_ids[s:e]).strip() for s, e in enc.prefix_option_spans]
    assert texts[:2] == ["(1) true: it holds", "(2) false: it does not"]
    assert texts[2:] == ["(1) x", "(2) y", "(3) z"]
    assert all(e <= enc.prefix_len for _, e in enc.prefix_option_spans)


def test_state_range_decodes_to_state(tok):
    ex = DecisionExample("The parcel arrived damaged and late.", [q()], "t")
    enc = encode(ex, tok)
    s, e = enc.state_range
    assert enc.prefix_len <= s < e
    assert tok.decode(enc.input_ids[s:e]).strip() == "The parcel arrived damaged and late."


def test_state_range_on_truncated_state(tok):
    ex = DecisionExample("word " * 3000, [q()], "t")
    enc = encode(ex, tok, max_len=256)
    s, e = enc.state_range
    assert e - s >= 1 and e <= enc.option_spans[0][0] and s >= enc.prefix_len


def test_state_range_empty_state(tok):
    enc = encode(DecisionExample("", [q()], "t"), tok)
    s, e = enc.state_range
    assert s == e and s >= enc.prefix_len
