"""Converters from public datasets to DecisionExample, plus a loader."""

import json
import random
from collections.abc import Callable, Iterator

from er.data.schema import DecisionExample, Question, validate

NLI_OPTIONS = ["entailment", "neutral", "contradiction"]
NLI_DEFS = [
    "the hypothesis must be true if the premise is true",
    "the hypothesis may or may not be true",
    "the hypothesis must be false if the premise is true",
]


def _one(state, qid, instr, kind, options, answer, source, defs=None, soft=None, split=None):
    return DecisionExample(state, [Question(qid, instr, kind, options, defs, answer, soft)], source, split=split)


def _need(cond: bool, what: str):
    if not cond:
        raise ValueError(f"unlabeled or malformed row: {what}")


def boolq(row):
    return _one(row["passage"], "answer", row["question"].rstrip("?") + "?", "boolean",
                ["yes", "no"], 0 if row["answer"] else 1, "boolq")


def _nli(source):
    def conv(row):
        _need(row["label"] in (0, 1, 2), f"label {row['label']}")
        state = f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}"
        return _one(state, "relation", "How does the premise relate to the hypothesis?", "choice",
                    NLI_OPTIONS, row["label"], source, NLI_DEFS)
    return conv


def paws(row):
    _need(row["label"] in (0, 1), f"label {row['label']}")
    state = f"Sentence 1: {row['sentence1']}\nSentence 2: {row['sentence2']}"
    return _one(state, "same_meaning", "Do the two sentences mean the same thing?", "boolean",
                ["yes", "no"], 0 if row["label"] == 1 else 1, "paws")


def _lettered(source):
    def conv(row):
        labels, texts = row["choices"]["label"], row["choices"]["text"]
        _need(row["answerKey"] in labels, f"answerKey {row['answerKey']}")
        return _one(row["question"], "answer", "Which answer is correct?", "choice",
                    list(texts), labels.index(row["answerKey"]), source)
    return conv


def hellaswag(row):
    _need(str(row.get("label", "")).isdigit(), "label")
    return _one(row["ctx"], "ending", "Which ending is most likely?", "choice",
                list(row["endings"]), int(row["label"]), "hellaswag")


def piqa(row):
    _need(row["label"] in (0, 1), f"label {row['label']}")
    return _one(f"Goal: {row['goal']}", "solution", "Which solution achieves the goal?", "choice",
                [row["sol1"], row["sol2"]], row["label"], "piqa")


def sst2(row):
    _need(row["label"] in (0, 1), f"label {row['label']}")
    return _one(row["sentence"], "sentiment", "What is the sentiment of the text?", "boolean",
                ["positive", "negative"], 0 if row["label"] == 1 else 1, "sst2")


def _intent(source):
    def conv(row):
        names, gold = row["label_names"], row["intent_name"]
        _need(gold in names, f"intent {gold}")
        rng = random.Random(row["text"])
        negatives = rng.sample([n for n in names if n != gold], min(31, len(names) - 1))
        options = negatives + [gold]
        rng.shuffle(options)
        pretty = [o.replace("_", " ") for o in options]
        return _one(row["text"], "intent", "What does the user want?", "choice",
                    pretty, options.index(gold), source)
    return conv


clinc150 = _intent("clinc150")


def civil_comments(row):
    return _one(row["text"], "toxic", "Is this comment toxic?", "boolean",
                ["yes", "no"], 0 if row["toxicity"] >= 0.5 else 1, "civil_comments")


def toxic_chat(row):
    _need(row["toxicity"] in (0, 1), f"toxicity {row['toxicity']}")
    return _one(row["user_input"], "toxic", "Is this prompt toxic?", "boolean",
                ["yes", "no"], 0 if row["toxicity"] == 1 else 1, "toxic_chat")


def sciq(row):
    options = [row["correct_answer"], row["distractor1"], row["distractor2"], row["distractor3"]]
    _need(all(isinstance(o, str) and o for o in options), "options")
    rng = random.Random(row["question"])
    order = list(range(4))
    rng.shuffle(order)
    state = f"{row['support']}\n\n{row['question']}".strip() if row.get("support") else row["question"]
    return _one(state, "answer", "Which answer is correct?", "choice",
                [options[i] for i in order], order.index(0), "sciq")


def openbookqa(row):
    return _lettered("openbookqa")({"question": row["question_stem"], "choices": row["choices"],
                                    "answerKey": row["answerKey"]})


def scitail(row):
    labels = {"entails": 0, "entailment": 0, "neutral": 1}
    _need(row["label"] in labels, f"label {row['label']}")
    state = f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}"
    return _one(state, "relation", "Does the premise support the hypothesis?", "choice",
                ["entailment", "neutral"], labels[row["label"]], "scitail", NLI_DEFS[:2])


def fin_sentiment(row):
    _need(row["label"] in (0, 1, 2), f"label {row['label']}")
    return _one(row["text"], "sentiment", "What is the market sentiment of this tweet?", "choice",
                ["bearish", "bullish", "neutral"], row["label"], "fin_sentiment")


def sms_spam(row):
    _need(row["label"] in (0, 1), f"label {row['label']}")
    return _one(row["sms"], "spam", "Is this message spam?", "boolean",
                ["yes", "no"], 0 if row["label"] == 1 else 1, "sms_spam")


def sentiment3(row):
    _need(row["label"] in (0, 1, 2), f"label {row['label']}")
    return _one(row["text"].strip(), "sentiment", "What is the sentiment of this text?", "choice",
                ["negative", "neutral", "positive"], row["label"], "sentiment3")


def amazon_polarity(row):
    _need(row["label"] in (0, 1), f"label {row['label']}")
    return _one(f"{row['title']}\n{row['content']}", "sentiment", "Is this review positive or negative?", "choice",
                ["negative", "positive"], row["label"], "amazon_polarity")


def spam_detect(row):
    _need(row["label"] in ("spam", "not_spam"), f"label {row['label']}")
    return _one(row["text"].strip(), "spam", "Is this unsolicited spam?", "boolean",
                ["yes", "no"], 0 if row["label"] == "spam" else 1, "spam_detect")


def telegram_spam(row):
    _need(row["text_type"] in ("spam", "ham"), f"label {row['text_type']}")
    return _one(row["text"].strip(), "spam", "Is this unsolicited spam?", "boolean",
                ["yes", "no"], 0 if row["text_type"] == "spam" else 1, "telegram_spam")


def typed_decisions(row):
    qs = json.loads(row["questions"])
    gold = json.loads(row["gold"])
    questions = []
    for qid, spec in qs.items():
        t = spec["type"]
        crit = spec.get("criteria")
        if t == "noul":
            kind, options = "boolean", ["false", "true"]
            defs = [crit["false"], crit["true"]] if crit else None
        elif t == "choice":
            kind, options, defs = "choice", list(crit.keys()), list(crit.values())
        elif t == "score":
            kind, options, defs = "score", [str(i) for i in range(len(crit))], list(crit)
        else:
            raise ValueError(f"unknown typed-decisions type {t!r}")
        probs = gold[qid]["probabilities"]
        soft = [float(probs[o]) for o in options]
        total = sum(soft)
        soft = [p / total for p in soft]
        answer = max(range(len(soft)), key=soft.__getitem__)
        questions.append(Question(qid, spec["instructions"], kind, options, defs, answer, soft))
    return DecisionExample(row["state"], questions, "typed_decisions", split=row.get("split"))


CONVERTERS: dict[str, Callable[[dict], DecisionExample]] = {
    "boolq": boolq,
    "mnli": _nli("mnli"),
    "anli_r1": _nli("anli_r1"),
    "anli_r2": _nli("anli_r2"),
    "anli_r3": _nli("anli_r3"),
    "paws": paws,
    "arc_challenge": _lettered("arc_challenge"),
    "commonsense_qa": _lettered("commonsense_qa"),
    "hellaswag": hellaswag,
    "piqa": piqa,
    "sst2": sst2,
    "clinc150": clinc150,
    "banking77": _intent("banking77"),
    "massive": _intent("massive"),
    "toxic_chat": toxic_chat,
    "sciq": sciq, "openbookqa": openbookqa, "scitail": scitail,
    "fin_sentiment": fin_sentiment, "sms_spam": sms_spam,
    "civil_comments": civil_comments,
    "sentiment3": sentiment3, "amazon_polarity": amazon_polarity,
    "spam_detect": spam_detect, "telegram_spam": telegram_spam,
    "typed_decisions": typed_decisions,
}

FAMILY: dict[str, str] = {
    "boolq": "bool_qa",
    "mnli": "nli", "anli_r1": "nli", "anli_r2": "nli", "anli_r3": "nli",
    "paws": "paraphrase",
    "arc_challenge": "mc_reasoning", "commonsense_qa": "mc_reasoning",
    "hellaswag": "mc_reasoning", "piqa": "mc_reasoning",
    "sst2": "sentiment",
    "clinc150": "intent", "banking77": "intent", "massive": "intent",
    "toxic_chat": "moderation",
    "sciq": "mc_reasoning", "openbookqa": "mc_reasoning", "scitail": "nli",
    "fin_sentiment": "sentiment", "sms_spam": "moderation",
    "civil_comments": "moderation",
    "sentiment3": "sentiment", "amazon_polarity": "sentiment",
    "spam_detect": "moderation", "telegram_spam": "moderation",
    "typed_decisions": "typed_decisions",
    "synth_count": "counting",
}

# name -> (hub id, config, {logical split: hub split})
SOURCES: dict[str, tuple[str, str | None, dict[str, str]]] = {
    "boolq": ("google/boolq", None, {"train": "train", "test": "validation"}),
    "mnli": ("nyu-mll/glue", "mnli", {"train": "train", "test": "validation_matched"}),
    "anli_r1": ("facebook/anli", None, {"train": "train_r1", "test": "test_r1"}),
    "anli_r2": ("facebook/anli", None, {"train": "train_r2", "test": "test_r2"}),
    "anli_r3": ("facebook/anli", None, {"train": "train_r3", "test": "test_r3"}),
    "paws": ("google-research-datasets/paws", "labeled_final", {"train": "train", "test": "test"}),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", {"train": "train", "test": "test"}),
    "commonsense_qa": ("tau/commonsense_qa", None, {"train": "train", "test": "validation"}),
    "hellaswag": ("Rowan/hellaswag", None, {"train": "train", "test": "validation"}),
    "piqa": ("ybisk/piqa", None, {"train": "train", "test": "validation"}),
    "sst2": ("stanfordnlp/sst2", None, {"train": "train", "test": "validation"}),
    "clinc150": ("clinc/clinc_oos", "plus", {"train": "train", "test": "test"}),
    "banking77": ("PolyAI/banking77", None, {"train": "train", "test": "test"}),
    "massive": ("mteb/amazon_massive_intent", "en", {"train": "train", "test": "test"}),
    "toxic_chat": ("lmsys/toxic-chat", "toxicchat0124", {"train": "train", "test": "test"}),
    "sciq": ("allenai/sciq", None, {"test": "test"}),
    "openbookqa": ("allenai/openbookqa", "main", {"test": "test"}),
    "scitail": ("allenai/scitail", "dgem_format", {"test": "test"}),
    "fin_sentiment": ("zeroshot/twitter-financial-news-sentiment", None, {"test": "validation"}),
    "sms_spam": ("ucirvine/sms_spam", "plain_text", {"test": "train"}),
    "civil_comments": ("google/civil_comments", None, {"train": "train", "test": "test"}),
    "typed_decisions": ("LocalLLaMA/typed-decisions", "all", {"train": "train", "test": "test"}),
    "sentiment3": ("Sp1786/multiclass-sentiment-analysis-dataset", None, {"train": "train", "test": "test"}),
    "amazon_polarity": ("fancyzhx/amazon_polarity", None, {"train": "train", "test": "test"}),
    "spam_detect": ("Deysi/spam-detection-dataset", None, {"train": "train", "test": "test"}),
    "telegram_spam": ("thehamkercat/telegram-spam-ham", None, {"train": "train"}),
}


def load_source(name: str, split: str, limit: int | None = None) -> Iterator[DecisionExample]:
    """Stream valid DecisionExamples from a Hub dataset; malformed/unlabeled rows are skipped."""
    from datasets import load_dataset

    hub_id, config, splits = SOURCES[name]
    ds = load_dataset(hub_id, config, split=splits[split])
    label_names, label_of = None, None
    if name == "clinc150":
        label_names = ds.features["intent"].names
        label_of = lambda r: label_names[r["intent"]]  # noqa: E731
    elif name == "banking77":
        label_names = ds.features["label"].names
        label_of = lambda r: label_names[r["label"]]  # noqa: E731
    elif name == "massive":
        label_names = sorted(set(ds["label_text"]))
        label_of = lambda r: r["label_text"]  # noqa: E731
    conv = CONVERTERS[name]
    n = 0
    for row in ds:
        if label_names is not None:
            row = {"text": row["text"], "intent_name": label_of(row), "label_names": label_names}
        try:
            ex = conv(row)
            validate(ex)
        except (ValueError, KeyError):
            continue
        ex.split = split
        yield ex
        n += 1
        if limit is not None and n >= limit:
            return

# Licenses (see data/LICENSES.md). False = eval only: license forbids or does not clearly allow
# redistributing weights trained on it.
TRAINABLE: dict[str, bool] = {name: True for name in CONVERTERS}
TRAINABLE.update({"anli_r1": False, "anli_r2": False, "anli_r3": False, "piqa": False, "sst2": False,
                  "toxic_chat": False})
# Held-out sets neither our model nor (to our knowledge) Laya trained on. Never trained on.
UNSEEN_SOURCES = ["sciq", "openbookqa", "scitail", "fin_sentiment", "sms_spam"]
TRAINABLE.update({n: False for n in UNSEEN_SOURCES})



def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def drop_overlap(train: list[DecisionExample], held_out: list[DecisionExample]) -> list[DecisionExample]:
    """Training examples whose state text (case and spacing ignored) does not appear in any held-out example."""
    seen = {_norm(e.state) for e in held_out}
    return [e for e in train if _norm(e.state) not in seen]
