"""Synthetic data: counting, paraphrase groups, long states, definition swaps."""

import copy
import hashlib
import math
import random

from er.data.schema import MAX_INTEGER, DecisionExample, Question

ITEMS = ["apple", "pear", "plum", "fig", "kiwi", "lime", "mango", "peach", "grape", "melon",
         "cherry", "lemon", "date", "guava", "papaya", "olive", "berry", "quince", "apricot", "lychee"]
FILLER = ["the", "a", "report", "said", "that", "team", "moved", "quickly", "after", "review",
          "and", "then", "noted", "several", "issues", "with", "logs", "before", "release", "today"]
ENTRIES = ["restart worker", "rotate key", "check disk", "update index", "flush cache",
           "renew cert", "scale pods", "page on-call", "archive logs", "patch kernel"]


def _log_uniform(rng: random.Random) -> int:
    return min(MAX_INTEGER, int(math.exp(rng.uniform(0, math.log(MAX_INTEGER + 1)))) - 1)


def _count_example(rng: random.Random, i: int) -> DecisionExample:
    n = _log_uniform(rng)
    style = rng.choice(["list", "words", "bullets"])
    if style == "bullets":
        lines = [f"- {rng.choice(ENTRIES)} #{k + 1}" for k in range(n)]
        state = "Runbook entries:\n" + "\n".join(lines)
        instr = "How many entries are in the list?"
    else:
        target = rng.choice(ITEMS)
        others = [w for w in (ITEMS if style == "list" else FILLER) if w != target]
        tokens = [target] * n + [rng.choice(others) for _ in range(rng.randint(0, n + 20))]
        rng.shuffle(tokens)
        state = ("Items: " + ", ".join(tokens)) if style == "list" else " ".join(tokens)
        instr = f'How many times does "{target}" appear?'
    return DecisionExample(state, [Question("count", instr, "integer", [], None, n)], "synth_count")


def make_counting(n: int, seed: int) -> list[DecisionExample]:
    rng = random.Random(seed)
    return [_count_example(rng, i) for i in range(n)]


PARA_TEMPLATES = [
    "{q}", "Answer this: {q}", "Question: {q}", "Please decide: {q}", "Based on the state, {ql}",
    "{q} Choose one.", "I need to know: {q}", "Considering everything above, {ql}",
    "Tell me: {q}", "Decide carefully: {q}",
]


def _lower_first(s: str) -> str:
    return s[:1].lower() + s[1:]


def make_paraphrase_groups(examples: list[DecisionExample], k: int, seed: int) -> list[DecisionExample]:
    """k rewordings per example; all share one group_id, answers unchanged."""
    if not 2 <= k <= len(PARA_TEMPLATES):
        raise ValueError(f"k must be 2..{len(PARA_TEMPLATES)}, got {k}")
    rng = random.Random(seed)
    out = []
    for ex in examples:
        gid = "para-" + hashlib.sha1((ex.state + ex.questions[0].instructions).encode()).hexdigest()[:12]
        for t in rng.sample(PARA_TEMPLATES, k):
            new = copy.deepcopy(ex)
            for qq in new.questions:
                qq.instructions = t.format(q=qq.instructions, ql=_lower_first(qq.instructions))
            new.group_id = gid
            out.append(new)
    return out


NOISE = [
    "[{t}] heartbeat ok from node-{n}",
    "[{t}] cache hit ratio {p}% on shard {n}",
    "[{t}] scheduled job sync-{n} finished without changes",
    "[{t}] unrelated ticket #{n}: user asked about invoice formatting",
    "[{t}] metrics exporter scraped {n} series",
    "[{t}] background compaction of segment {n} completed",
]


def _noise_line(rng: random.Random) -> str:
    return rng.choice(NOISE).format(t=f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}",
                                    n=rng.randint(1, 9999), p=rng.randint(1, 99))


def make_long_states(examples: list[DecisionExample], target_tokens: tuple[int, int], tokenizer,
                     seed: int) -> list[DecisionExample]:
    """Wrap each state in unrelated log noise until its token count is inside target_tokens."""
    lo, hi = target_tokens
    rng = random.Random(seed)
    out = []
    for ex in examples:
        goal = rng.randint(lo, hi)
        before, after = [], []
        def build():
            return ("Unrelated log excerpt:\n" + "\n".join(before) + "\n\nRecord:\n" + ex.state
                    + "\n\nUnrelated log excerpt:\n" + "\n".join(after))
        while len(tokenizer(build()).input_ids) < goal:
            for _ in range(10):
                (before if rng.random() < 0.5 else after).append(_noise_line(rng))
        while len(tokenizer(build()).input_ids) > hi:
            (after if after else before).pop()
        new = copy.deepcopy(ex)
        new.state = build()
        new.source = ex.source + "_long"
        out.append(new)
    return out


def _derangement(n: int, rng: random.Random) -> list[int]:
    while True:
        p = list(range(n))
        rng.shuffle(p)
        if all(i != v for i, v in enumerate(p)):
            return p


def make_definition_swaps(examples: list[DecisionExample], seed: int) -> list[DecisionExample]:
    """Rebind definitions to different option names; gold (and soft labels) follow the definition."""
    rng = random.Random(seed)
    out = []
    for ex in examples:
        new = copy.deepcopy(ex)
        changed = False
        for qq in new.questions:
            if qq.definitions is None or len(qq.options) < 2:
                continue
            perm = _derangement(len(qq.options), rng)  # option i now carries definition perm[i]
            old_defs, old_soft = qq.definitions, qq.soft
            qq.definitions = [old_defs[perm[i]] for i in range(len(perm))]
            qq.answer = perm.index(qq.answer)
            if old_soft is not None:
                qq.soft = [old_soft[perm[i]] for i in range(len(perm))]
            changed = True
        if changed:
            new.source = ex.source + "_defswap"
            out.append(new)
    return out


def make_placeholder_names(examples: list[DecisionExample], seed: int) -> list[DecisionExample]:
    """Rename options to option_a, option_b, ... in a shuffled order; only the definitions say what each means.

    Gold and soft labels follow their definition. Questions without definitions are left as they are."""
    rng = random.Random(seed)
    out = []
    for ex in examples:
        new = copy.deepcopy(ex)
        changed = False
        for qq in new.questions:
            if qq.definitions is None or len(qq.options) < 2:
                continue
            order = list(range(len(qq.options)))
            rng.shuffle(order)  # new position i holds old option order[i]
            qq.definitions = [qq.definitions[j] for j in order]
            if qq.soft is not None:
                qq.soft = [qq.soft[j] for j in order]
            qq.answer = order.index(qq.answer)
            qq.options = [f"option_{_letters(i)}" for i in range(len(order))]
            changed = True
        if changed:
            new.source = ex.source + "_placeholder"
            out.append(new)
    return out


def _letters(i: int) -> str:
    """0 -> a, 25 -> z, 26 -> aa (enough for MAX_OPTIONS = 32)."""
    return chr(ord("a") + i) if i < 26 else "a" + chr(ord("a") + i - 26)


# Definitions for general sources that ship without them, aligned with each converter's option order.
GENERAL_DEFS: dict[str, list[str]] = {
    "sentiment3": ["the writer expresses displeasure, criticism or sadness",
                   "the writer states facts or asks without clear feeling",
                   "the writer expresses pleasure, praise or happiness"],
    "spam_detect": ["unsolicited bulk or promotional message, scam or bait", "a genuine message meant for the reader"],
    "telegram_spam": ["unsolicited bulk or promotional message, scam or bait", "a genuine message meant for the reader"],
    "civil_comments": ["rude, insulting, hateful or threatening language", "civil language, even if it disagrees"],
    "paws": ["both sentences describe the same situation with the same roles",
             "the sentences differ in who did what, or in another fact"],
    "boolq": ["the passage supports the statement in the question", "the passage contradicts the statement in the question"],
}

DISTRACT_HEADS = [("Other entries:", "Entry to judge:"), ("Surrounding material (ignore):", "Target:"),
                  ("Background items:", "Item in question:"), ("Earlier messages:", "Message under review:")]


def add_definitions(examples: list[DecisionExample], defs_by_source: dict[str, list[str]]) -> list[DecisionExample]:
    """Copies of the examples whose source has definitions, with them filled in where missing."""
    out = []
    for ex in examples:
        defs = defs_by_source.get(ex.source)
        if defs is None:
            continue
        new = copy.deepcopy(ex)
        for q in new.questions:
            if q.definitions is None and len(q.options) == len(defs):
                q.definitions = list(defs)
        out.append(new)
    return out


def make_distractor_long(examples: list[DecisionExample], pool: list[DecisionExample], target_tokens: tuple[int, int],
                         tokenizer, seed: int) -> list[DecisionExample]:
    """Bury each state among other, unrelated states until its token count is inside target_tokens.

    Unlike make_long_states (used to build td_long_test) the filler is real text from other examples and the
    section headings vary, so the long test set's log-noise format stays unseen in training."""
    lo, hi = target_tokens
    rng = random.Random(seed)
    out = []
    for ex in examples:
        goal = rng.randint(lo, hi)
        other_head, target_head = rng.choice(DISTRACT_HEADS)
        before, after = [], []
        def build():
            parts = []
            if before:
                parts.append(other_head + "\n" + "\n---\n".join(before))
            parts.append(target_head + "\n" + ex.state)
            if after:
                parts.append(other_head + "\n" + "\n---\n".join(after))
            return "\n\n".join(parts)
        while len(tokenizer(build()).input_ids) < goal:
            (before if rng.random() < 0.5 else after).append(rng.choice(pool).state)
        while len(tokenizer(build()).input_ids) > hi and (before or after):
            (after if after else before).pop()
        new = copy.deepcopy(ex)
        new.state = build()
        new.source = ex.source + "_distract"
        out.append(new)
    return out
