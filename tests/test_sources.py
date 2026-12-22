import json
from pathlib import Path

import pytest

from er.data.schema import validate
from er.data.sources import CONVERTERS, FAMILY, SOURCES

TD_ROW = json.loads((Path(__file__).parent / "fixtures" / "td_row.json").read_text())

CLINC_NAMES = [f"intent_{i}" for i in range(150)] + ["oos"]
CLINC_ROW = {"text": "book me a flight", "intent_name": "intent_42", "label_names": CLINC_NAMES}

FIXTURES = [
    ("boolq", {"question": "is water wet", "passage": "Water is wet.", "answer": True}, [0]),
    ("mnli", {"premise": "A man sleeps.", "hypothesis": "A man is awake.", "label": 2}, [2]),
    ("anli_r3", {"premise": "p", "hypothesis": "h", "label": 1}, [1]),
    ("paws", {"sentence1": "a b", "sentence2": "b a", "label": 1}, [0]),
    ("arc_challenge", {"question": "2+2?", "choices": {"text": ["3", "4"], "label": ["A", "B"]}, "answerKey": "B"}, [1]),
    ("commonsense_qa", {"question": "q?", "choices": {"label": ["A", "B", "C"], "text": ["x", "y", "z"]}, "answerKey": "C"}, [2]),
    ("hellaswag", {"ctx": "He opens the door", "endings": ["and walks in.", "e2", "e3", "e4"], "label": "0"}, [0]),
    ("piqa", {"goal": "boil water", "sol1": "use a pot", "sol2": "use a sieve", "label": 0}, [0]),
    ("sst2", {"sentence": "great film", "label": 1}, [0]),
    ("civil_comments", {"text": "you are awful", "toxicity": 0.8}, [0]),
    ("sentiment3", {"text": "That sucks to hear", "label": 0, "sentiment": "negative"}, [0]),
    ("sentiment3", {"text": "Any plans for sub tasks?", "label": 1, "sentiment": "neutral"}, [1]),
    ("amazon_polarity", {"title": "Great", "content": "Works well.", "label": 1}, [1]),
    ("spam_detect", {"text": "Get rich quick!", "label": "spam"}, [0]),
    ("spam_detect", {"text": "looking for datasets", "label": "not_spam"}, [1]),
    ("telegram_spam", {"text_type": "ham", "text": "see you at 5"}, [1]),
]


@pytest.mark.parametrize("name,row,expected_answers", FIXTURES)
def test_converter_maps_fixture(name, row, expected_answers):
    ex = CONVERTERS[name](row)
    validate(ex)
    assert [qq.answer for qq in ex.questions] == expected_answers and ex.source == name


def test_unlabeled_rows_rejected():
    with pytest.raises(ValueError):
        CONVERTERS["mnli"]({"premise": "p", "hypothesis": "h", "label": -1})


def test_typed_decisions_row_maps_all_five_questions():
    ex = CONVERTERS["typed_decisions"](TD_ROW)
    validate(ex)
    kinds = {qq.qid: qq.kind for qq in ex.questions}
    assert kinds == {"action": "choice", "needs_review": "boolean", "outcome": "choice", "risk": "score", "urgency": "score"}
    risk = next(qq for qq in ex.questions if qq.qid == "risk")
    assert risk.options == ["0", "1", "2", "3"] and risk.answer == 1
    assert risk.soft == pytest.approx([0.3, 0.616667, 0.076667, 0.006667], abs=1e-4)
    nr = next(qq for qq in ex.questions if qq.qid == "needs_review")
    assert nr.options == ["false", "true"] and nr.definitions[1] == "A human should inspect this run."
    assert ex.state.startswith("{") and ex.split == "test"


def test_clinc_caps_options_at_32_and_keeps_gold():
    ex = CONVERTERS["clinc150"](CLINC_ROW)
    qq = ex.questions[0]
    assert len(qq.options) == 32 and qq.options[qq.answer] == "intent 42"
    assert CONVERTERS["clinc150"](CLINC_ROW).questions[0].options == qq.options  # deterministic


def test_every_converter_has_family_and_source():
    assert set(CONVERTERS) <= set(FAMILY)
    assert set(CONVERTERS) == set(SOURCES)


def test_restricted_licenses_are_eval_only():
    from er.data.sources import TRAINABLE
    for name in ["anli_r1", "anli_r2", "anli_r3", "piqa", "sst2"]:
        assert TRAINABLE[name] is False
    assert TRAINABLE["boolq"] and TRAINABLE["typed_decisions"]
    assert set(TRAINABLE) == set(CONVERTERS)


def test_typed_decisions_noul_without_criteria():
    row = dict(TD_ROW)
    qs = json.loads(row["questions"])
    del qs["needs_review"]["criteria"]
    row["questions"] = json.dumps(qs)
    ex = CONVERTERS["typed_decisions"](row)
    validate(ex)
    nr = next(qq for qq in ex.questions if qq.qid == "needs_review")
    assert nr.options == ["false", "true"] and nr.definitions is None


INTENT_NAMES = [f"intent_{i}" for i in range(77)]


def test_banking77_samples_32_intent_options_with_gold():
    row = {"text": "my card has not arrived", "intent_name": "intent_11", "label_names": INTENT_NAMES}
    ex = CONVERTERS["banking77"](row)
    qq = ex.questions[0]
    assert len(qq.options) == 32 and qq.options[qq.answer] == "intent 11"
    assert ex.source == "banking77" and qq.kind == "choice"
    assert CONVERTERS["banking77"](row).questions[0].options == qq.options


def test_massive_uses_label_text_names():
    names = [f"domain_act_{i}" for i in range(60)]
    row = {"text": "wake me up at nine", "intent_name": "domain_act_7", "label_names": names}
    qq = CONVERTERS["massive"](row).questions[0]
    assert len(qq.options) == 32 and qq.options[qq.answer] == "domain act 7"


def test_toxic_chat_is_boolean_and_eval_only():
    from er.data.sources import TRAINABLE
    yes = CONVERTERS["toxic_chat"]({"user_input": "insult", "toxicity": 1}).questions[0]
    no = CONVERTERS["toxic_chat"]({"user_input": "hello", "toxicity": 0}).questions[0]
    assert yes.options == ["yes", "no"] and yes.answer == 0 and no.answer == 1
    assert TRAINABLE["toxic_chat"] is False
    assert TRAINABLE["banking77"] and TRAINABLE["massive"]
    assert FAMILY["banking77"] == FAMILY["massive"] == "intent"
    assert FAMILY["toxic_chat"] == "moderation"


def test_mixture_uses_every_source_by_license():
    from er.data.mixture import EVAL_SOURCES, TRAIN_SOURCES
    from er.data.sources import TRAINABLE
    assert all(TRAINABLE[n] for n in TRAIN_SOURCES)
    assert not any(TRAINABLE[n] for n in EVAL_SOURCES)
    assert {"banking77", "massive"} <= set(TRAIN_SOURCES) and "toxic_chat" in EVAL_SOURCES


def test_unseen_converters():
    from er.data.sources import TRAINABLE, UNSEEN_SOURCES
    sciq = CONVERTERS["sciq"]({"question": "What gas do plants absorb?", "correct_answer": "carbon dioxide",
                               "distractor1": "oxygen", "distractor2": "helium", "distractor3": "neon",
                               "support": "Plants take in carbon dioxide."}).questions[0]
    assert len(sciq.options) == 4 and sciq.options[sciq.answer] == "carbon dioxide"
    obqa = CONVERTERS["openbookqa"]({"question_stem": "Sun is a", "answerKey": "B",
                                      "choices": {"label": ["A", "B"], "text": ["moon", "star"]}}).questions[0]
    assert obqa.options[obqa.answer] == "star"
    st = CONVERTERS["scitail"]({"premise": "p", "hypothesis": "h", "label": "neutral"}).questions[0]
    assert st.options == ["entailment", "neutral"] and st.answer == 1
    fin = CONVERTERS["fin_sentiment"]({"text": "stocks up", "label": 1}).questions[0]
    assert fin.options[fin.answer] == "bullish"
    sms = CONVERTERS["sms_spam"]({"sms": "WIN cash", "label": 1}).questions[0]
    assert sms.options == ["yes", "no"] and sms.answer == 0
    assert set(UNSEEN_SOURCES) == {"sciq", "openbookqa", "scitail", "fin_sentiment", "sms_spam"}
    assert not any(TRAINABLE[n] for n in UNSEEN_SOURCES)


def test_new_training_sources_are_trainable_and_not_unseen():
    from er.data.sources import TRAINABLE, UNSEEN_SOURCES
    for name in ["sentiment3", "amazon_polarity", "spam_detect", "telegram_spam"]:
        assert TRAINABLE[name] and name not in UNSEEN_SOURCES and "train" in SOURCES[name][2]


def test_drop_overlap_removes_texts_seen_in_eval_sets():
    from er.data.schema import DecisionExample, Question
    from er.data.sources import drop_overlap
    mk = lambda s: DecisionExample(s, [Question("q", "?", "boolean", ["yes", "no"], None, 0)], "x")
    kept = drop_overlap([mk("Free  PRIZE now"), mk("hello there")], [mk("free prize now")])
    assert [e.state for e in kept] == ["hello there"]
