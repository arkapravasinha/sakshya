"""Prompt template and token-level encoding with option spans."""

from dataclasses import dataclass

from er.data.schema import DecisionExample, Question, validate

ELLIPSIS = " … "


@dataclass
class Encoded:
    input_ids: list[int]
    attention_mask: list[int]
    option_spans: list[tuple[int, int]]
    option_qidx: list[int]
    number_pos: list[int | None]
    prefix_len: int = 0   # tokens of the question block; identical for every state with the same questions
    prefix_option_spans: list[tuple[int, int]] | None = None  # each option's "(k) name[: def]" in the question block
    state_range: tuple[int, int] = (0, 0)                      # token span of the (possibly truncated) state


def _render_prefix(questions: list[Question]) -> tuple[str, list[tuple[int, int]]]:
    """Question block: depends only on the questions, so its KV cache can be reused across states.
    Returns the text and the char span of each option line "(k) name[: definition]"."""
    parts = ["Questions:"]
    pos = len(parts[0])
    spans: list[tuple[int, int]] = []

    def add(t: str) -> None:
        nonlocal pos
        parts.append(t)
        pos += len(t)
    for qi, qq in enumerate(questions):
        add(f"\nQuestion {qi + 1} [{qq.kind}]: {qq.instructions}")
        if qq.kind == "score":
            add(" (ordered levels, 0 = lowest)")
        if qq.kind == "integer":
            add("\n  (answer with an integer)")
            continue
        for k, name in enumerate(qq.options):
            body = name if qq.definitions is None else f"{name}: {qq.definitions[k]}"
            add("\n  ")
            spans.append((pos, pos + len(f"({k + 1}) {body}")))
            add(f"({k + 1}) {body}")
    return "".join(parts), spans


def _render_suffix(state: str, questions: list[Question]):
    """State, then a short answer list. Returns text, option char spans, option qidx, integer-prompt end chars."""
    parts: list[str] = []
    pos = 0
    opt_chars: list[tuple[int, int]] = []
    opt_q: list[int] = []
    num_chars: list[int | None] = []

    def add(t: str) -> int:
        nonlocal pos
        start = pos
        parts.append(t)
        pos += len(t)
        return start

    add("\n\nState:\n")
    state_chars = (add(state), pos)
    add("\n\nAnswers:")
    for qi, qq in enumerate(questions):
        add(f"\nQ{qi + 1}:")
        if qq.kind == "integer":
            add(" answer (integer):")
            num_chars.append(pos - 1)
            continue
        num_chars.append(None)
        for k, name in enumerate(qq.options):
            add(" ")
            body = f"({k + 1}) {name}"
            start = add(body)
            opt_chars.append((start, start + len(body)))
            opt_q.append(qi)
    return "".join(parts), opt_chars, opt_q, num_chars, state_chars


def _char_to_token_span(offsets, start: int, end: int) -> tuple[int, int]:
    toks = [i for i, (a, b) in enumerate(offsets) if b > start and a < end and b > a]
    return toks[0], toks[-1] + 1


def _token_at_char(offsets, ch: int) -> int:
    for i, (a, b) in enumerate(offsets):
        if a <= ch < b:
            return i
    raise ValueError(f"no token covers char {ch}")


def _truncate_middle(state: str, tokenizer, n_remove: int) -> str:
    ids = tokenizer(state, add_special_tokens=False).input_ids
    keep = len(ids) - n_remove
    if keep <= 0:
        return ""
    head, tail = keep // 2, keep - keep // 2
    return tokenizer.decode(ids[:head]) + ELLIPSIS + tokenizer.decode(ids[len(ids) - tail:])


def encode(ex: DecisionExample, tokenizer, max_len: int = 2048) -> Encoded:
    """[question block][state + answer list]. Tokenised in two parts so the question block's ids are identical
    for every state (cacheable). Truncates only the state, from the middle."""
    validate(ex)
    prefix_text, prefix_chars = _render_prefix(ex.questions)
    pre = tokenizer(prefix_text, add_special_tokens=False, return_offsets_mapping=True)
    prefix_ids = pre.input_ids
    budget = max_len - len(prefix_ids)
    state = ex.state
    for _ in range(8):
        text, opt_chars, opt_q, num_chars, state_chars = _render_suffix(state, ex.questions)
        out = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        n = len(out.input_ids)
        if n <= budget:
            break
        overflow = n - budget
        state_len = len(tokenizer(state, add_special_tokens=False).input_ids)
        if state_len == 0 or overflow + 8 > state_len:
            if state == "":
                raise ValueError(f"questions alone need {len(prefix_ids) + n} tokens, more than max_len={max_len}")
            state = ""
            continue
        state = _truncate_middle(state, tokenizer, overflow + 8)
    else:
        raise ValueError("could not fit example into max_len")
    if n > budget:
        raise ValueError(f"questions alone need {len(prefix_ids) + n} tokens, more than max_len={max_len}")

    P = len(prefix_ids)
    offsets = out.offset_mapping
    spans = [tuple(x + P for x in _char_to_token_span(offsets, a, b)) for a, b in opt_chars]
    number_pos = [None if c is None else _token_at_char(offsets, c) + P for c in num_chars]
    prefix_spans = [_char_to_token_span(pre.offset_mapping, a, b) for a, b in prefix_chars]
    a, b = state_chars
    if b > a:
        s0, s1 = _char_to_token_span(offsets, a, b)
        state_range = (s0 + P, s1 + P)
    else:
        at = next((i for i, (x, y) in enumerate(offsets) if y > a), len(offsets))
        state_range = (at + P, at + P)
    ids = list(prefix_ids) + list(out.input_ids)
    return Encoded(ids, [1] * len(ids), spans, opt_q, number_pos, P, prefix_spans, state_range)
