# EvidenceRace Core (M0–M3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, train and evaluate the EvidenceRace decision model (Qwen3-0.6B + LoRA backbone, looped Evidence Cell, urgency threshold, confidence head, number head). Compare it against a single-pass baseline, Laya and Jev's reported numbers on `LocalLLaMA/typed-decisions` (zero-shot and fine-tuned tracks), through the M1 go/no-go gate to M3.

**Architecture:** The backbone encodes one state plus K typed questions once. Option spans (name + definition) are pooled into option vectors tagged with their question id. A small weight-shared Evidence Cell loops up to T_max steps, adding per-option evidence to accumulators. Each question runs its own race and stops when its top-1/top-2 margin crosses B(t) = B0·(1−u)^t. A separate confidence head reads each question's trajectory and outputs P(correct).

**Tech Stack:** Python 3.12 (via `uv`), PyTorch (MPS), `transformers`, `peft`, `datasets`, `numpy`, `matplotlib`, `pytest`.

**Spec:** `docs/design/specs/2026-12-06-evidence-race-decision-model-design.md`

**Out of scope (separate plan after the M1 gate):** ONNX export, TypeScript SDK, browser demo, technical report, Hugging Face release, leaderboard submissions.

## Global Constraints

- Backbone: `Qwen/Qwen3-0.6B` (Apache 2.0), hidden size 1024. LoRA rank 16 on attention + MLP projections.
- Hardware: Apple M4 Max, 48 GB unified memory, ~77 GB free disk. Device order: `mps` → `cpu`. Set `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Question kinds: `boolean` (2 options; typed-decisions `noul`), `choice` (2–32 options), `score` (2–32 ordered levels), `integer` (0–1000).
- Train context length 2,048 tokens.
- Evidence Cell: 2 layers, hidden 1024, weights shared across steps, M = 8 memory slots, T_max = 8 at training.
- Urgency presets: `careful` = 0.0, `balanced` = 0.15, `fast` = 0.4. Threshold B(t) = B0 · (1 − u)^t.
- Training run cap: ~300k examples, ≤512 tokens average.
- **Primary scoreboard:** `LocalLLaMA/typed-decisions`, config `all`, test split (400 states × 5 questions). Zero-shot track: its train split is never used in training. Fine-tuned track: train on its train split only. Always report the two separately.
- Comparators: Laya `convaiinnovations/laya` (run locally, same Mac, same harness). Jev card-reported figures: accuracy 0.727, soft accuracy 0.580, Brier 0.148, ECE 0.144. Laya reported figures: 0.766 / 0.471 fine-tuned, 0.362 zero-shot.
- Speed: batch 1, warm, median of 100 runs, ms per state (all questions answered). Token cost = input tokens per state under each model's own tokenizer.
- Never use "Jev", "Laya" or TypeSafe naming in our code, package or model names. Package name: `er`.
- Every dataset's license is recorded in `data/LICENSES.md` before it is used.
- All reported numbers come from `eval/run_all.py` or `eval/speed.py` with fixed seeds, written to `results/`.
- Raw and processed data, checkpoints and HF caches are git-ignored.

## Review Focus

1. **Option count outside 2–32** (or a `boolean` without exactly 2 options): raise `ValueError` naming the count. Pinned in Task 2.
2. **Prompt longer than 2,048 tokens:** truncate the *state* from the middle; every question and option span must stay intact and correct. Pinned in Task 2.
3. **Mixed option counts and question counts in one batch:** padded option slots never win, never get probability mass, never count in conflict/entropy, and one question's race never affects another's stop decision. Pinned in Tasks 6, 9 and 11.
4. **MPS missing or an op unsupported:** device selection falls back to CPU and training still runs. Pinned in Task 1.
5. **Duplicate option names or definitions** (e.g. two options both "yes"): spans stay distinct per option. Pinned in Task 2.

---

## File Structure

```
pyproject.toml / .gitignore
er/device.py                # pick_device()
er/data/schema.py           # Question, DecisionExample, validate()
er/data/template.py         # encode()
er/data/sources.py          # public dataset converters (incl. typed-decisions)
er/data/synth.py            # counting, paraphrase, long-state, definition-swap generators
er/data/mixture.py          # build_splits(), JSONL io
er/model/backbone.py        # Backbone (Qwen3 + LoRA), pool_options()
er/model/losses.py          # target_ce(), consistency_kl()
er/model/baseline.py        # SinglePassModel
er/model/evidence_cell.py   # EvidenceCell, EvidenceRaceModel
er/model/number_head.py     # NumberHead, soft_target()
er/model/confidence.py      # trajectory_features(), ConfidenceHead
er/infer/decide.py          # Decision, decide(), calibrate_b0()
er/train/collate.py         # Batch, collate(), group_batches()
er/train/loop.py            # TrainConfig, train()
er/eval/metrics.py          # accuracy, soft_accuracy, ece, brier, consistency, escalate_precision, definition_follow_rate
eval/zero_shot.py           # Qwen3-1.7B log-prob baseline
eval/laya_runner.py         # Laya adapter
eval/speed.py               # latency + token cost benchmark
eval/run_all.py             # one-shot eval + ablations → results/
data/LICENSES.md
tests/…
results/
```

---

### Task 1: Project setup and device selection

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `er/__init__.py`, `er/device.py`
- Test: `tests/test_device.py`

**Interfaces:**
- Produces: `pick_device(prefer: str | None = None) -> torch.device`

- [ ] **Step 1:** In `the repo root`, run `git init`, create a `uv` venv pinned to Python 3.12, and add `pyproject.toml` with deps `torch`, `transformers`, `peft`, `datasets`, `numpy`, `matplotlib`, `pytest`. Add `.gitignore` covering `.venv/`, `data/raw/`, `data/processed/`, `checkpoints/`, `__pycache__/`, `.pytest_cache/`.
- [ ] **Step 2: Write failing tests**

```python
def test_pick_device_prefers_mps_when_available(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert pick_device().type == "mps"

def test_pick_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device().type == "cpu"

def test_pick_device_sets_mps_fallback_env():
    pick_device()
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"
```

- [ ] **Step 3:** Run `uv run pytest tests/test_device.py -v`. Expected: FAIL.
- [ ] **Step 4:** Implement `pick_device`. `prefer="cpu"` forces CPU.
- [ ] **Step 5:** Run the tests. Expected: PASS. Also run `uv run python -c "import torch; print(torch.backends.mps.is_available())"`. Expected: `True`.
- [ ] **Step 6:** Commit `chore: project setup and device selection`.

### Task 2: Schema, prompt template and encoding

**Files:**
- Create: `er/data/schema.py`, `er/data/template.py`
- Test: `tests/test_template.py`

**Interfaces:**
- Produces:
  - `@dataclass Question(qid: str, instructions: str, kind: Literal["boolean","choice","score","integer"], options: list[str], definitions: list[str] | None, answer: int, soft: list[float] | None = None)`.
    - `integer`: `options == []`; `answer` is the value.
    - `score`: options are level names `"0".."K-1"`, in order.
    - `soft`, when present, has the same length as `options` and sums to 1.
  - `@dataclass DecisionExample(state: str, questions: list[Question], source: str, group_id: str | None = None, split: str | None = None)`. Single-question datasets use one `Question`.
  - `validate(ex: DecisionExample) -> None` raises `ValueError`.
  - `@dataclass Encoded(input_ids: list[int], attention_mask: list[int], option_spans: list[tuple[int,int]], option_qidx: list[int], number_pos: list[int | None])`. Spans are flat across questions, token ranges `[start, end)`, each covering the option name + definition. `option_qidx[i]` is the index of the question option i belongs to. `number_pos[q]` is set only for `integer` questions.
  - `encode(ex: DecisionExample, tokenizer, max_len: int = 2048) -> Encoded`.
- Template: state, then for each question its instructions and options as `<opt k> name: definition </opt>` (plain-text markers, no new vocab). An `integer` question ends with `Answer (integer):`, and its `number_pos` is that line's last token.

- [ ] **Step 1: Write failing tests** (use the real Qwen3-0.6B tokenizer; it caches after first download)

```python
def q(kind="choice", options=("yes", "no"), defs=None, answer=0, qid="q"):
    return Question(qid, "Is it?", kind, list(options), defs, answer)

def test_option_spans_cover_name_and_definition(tok):
    ex = DecisionExample("state", [q("boolean", ["true", "false"], ["it holds", "it does not"])], "t")
    enc = encode(ex, tok)
    assert [tok.decode(enc.input_ids[s:e]).strip() for s, e in enc.option_spans] == ["true: it holds", "false: it does not"]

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
    bad = q(); bad.soft = [0.5, 0.2]
    with pytest.raises(ValueError):
        validate(DecisionExample("s", [bad], "t"))

def test_long_state_truncated_questions_intact(tok):
    ex = DecisionExample("word " * 5000, [q("choice", ["alpha", "beta", "gamma"], answer=1)], "t")
    enc = encode(ex, tok, max_len=2048)
    assert len(enc.input_ids) <= 2048
    assert [tok.decode(enc.input_ids[s:e]).strip() for s, e in enc.option_spans] == ["alpha", "beta", "gamma"]

def test_duplicate_options_get_distinct_spans(tok):
    enc = encode(DecisionExample("s", [q("choice", ["yes", "yes", "no"], answer=2)], "t"), tok)
    assert len(set(enc.option_spans)) == 3

def test_integer_question_has_number_pos(tok):
    enc = encode(DecisionExample("s", [q("integer", [], answer=7)], "t"), tok)
    assert enc.option_spans == [] and enc.number_pos == [len(enc.input_ids) - 1]

def test_answer_index_out_of_range_rejected():
    with pytest.raises(ValueError):
        validate(DecisionExample("s", [q("choice", ["a", "b"], answer=5)], "t"))
```

- [ ] **Step 2:** Run `uv run pytest tests/test_template.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Locate spans with the tokenizer's offset mapping. Truncation removes tokens from the middle of the state only, inserting `…`. If questions alone exceed `max_len`, raise `ValueError`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat: decision schema and prompt encoding`.

### Task 3: Dataset converters (public + typed-decisions) and license register

**Files:**
- Create: `er/data/sources.py`, `data/LICENSES.md`
- Test: `tests/test_sources.py`

**Interfaces:**
- Consumes: `Question`, `DecisionExample`, `validate`.
- Produces:
  - `CONVERTERS: dict[str, Callable[[dict], DecisionExample]]` and `FAMILY: dict[str, str]`.
  - `load_source(name: str, split: str, limit: int | None = None) -> Iterator[DecisionExample]`.
- Sources:
  - `boolq`: boolean, passage → state.
  - `mnli`, `anli_r1`, `anli_r2`, `anli_r3`: choice entailment/neutral/contradiction, with one-line definitions.
  - `paws`: boolean, "same meaning?".
  - `arc_challenge`, `commonsense_qa`, `hellaswag`, `piqa`: choice.
  - `sst2`: boolean positive/negative.
  - `clinc150`: choice. Sample 31 negatives plus the gold label, fixed seed.
  - `civil_comments`: boolean toxic, using toxicity ≥ 0.5.
  - `typed_decisions`: `LocalLLaMA/typed-decisions`, config `all`. `state` is the JSON string. Each entry in `questions` becomes a `Question`:
    - `noul` → `boolean` with options `["false", "true"]`.
    - `choice` → `choice`, with options in criteria order.
    - `score` → `score`, with levels `"0".."K-1"` from the criteria list.
    - Definitions come from `criteria`.
    - `answer` = argmax of `gold[q].probabilities`; `soft` = those probabilities, in option order.
    - Family `typed_decisions`. **Never included in the zero-shot training mix** (enforced in Task 5).
  - QQP and Amazon polarity from the spec's candidate list are left out: PAWS and SST-2 already cover those families.

- [ ] **Step 1:** Fill `data/LICENSES.md` (license + Hub id for each). Drop any source whose license forbids redistributing derived weights, and note why.
- [ ] **Step 2: Write failing tests** with one hand-written fixture row per converter (offline):

```python
@pytest.mark.parametrize("name,row,expected_answers", FIXTURES)
def test_converter_maps_fixture(name, row, expected_answers):
    ex = CONVERTERS[name](row)
    validate(ex)
    assert [qq.answer for qq in ex.questions] == expected_answers and ex.source == name

def test_typed_decisions_row_maps_all_five_questions():
    ex = CONVERTERS["typed_decisions"](TD_ROW)   # TD_ROW = test row agent_trace_observability_000000, copied into tests/fixtures
    kinds = {qq.qid: qq.kind for qq in ex.questions}
    assert kinds == {"action": "choice", "needs_review": "boolean", "outcome": "choice", "risk": "score", "urgency": "score"}
    risk = next(qq for qq in ex.questions if qq.qid == "risk")
    assert risk.options == ["0", "1", "2", "3"] and risk.answer == 1
    assert risk.soft == pytest.approx([0.3, 0.616667, 0.076667, 0.006667])

def test_clinc_caps_options_at_32_and_keeps_gold(): ...

def test_every_converter_has_family():
    assert set(CONVERTERS) <= set(FAMILY)
```

- [ ] **Step 3:** Run the tests. Expected: FAIL.
- [ ] **Step 4:** Implement.
- [ ] **Step 5:** Run the tests. Expected: PASS. Smoke-test: `load_source('typed_decisions','test',1)` prints a valid example with 5 questions.
- [ ] **Step 6:** Commit `feat: dataset converters incl. typed-decisions`.

### Task 4: Synthetic generators (counting, paraphrase, long-state, definition-swap)

**Files:**
- Create: `er/data/synth.py`
- Test: `tests/test_synth.py`

**Interfaces:**
- Produces:
  - `make_counting(n: int, seed: int) -> list[DecisionExample]`: one `integer` question each, source `synth_count`, family `counting`. Counts are log-uniform over 0–1000.
  - `make_paraphrase_groups(examples, k: int, seed: int) -> list[DecisionExample]`: k template rewordings of each question's instructions. All share a `group_id`; options and answers stay identical.
  - `make_long_states(examples, target_tokens: tuple[int,int] = (1000, 4000), tokenizer, seed: int) -> list[DecisionExample]`: inserts realistic noise (log lines, extra trace steps, unrelated tickets) into the state without changing the facts that determine the gold answer. Source gets a `_long` suffix.
  - `make_definition_swaps(examples, seed: int) -> list[DecisionExample]`: for questions with definitions and ≥ 2 options, permutes which definition is bound to which name. The gold answer becomes the option whose **new definition** matches the original gold definition. Source gets a `_defswap` suffix.

- [ ] **Step 1: Write failing tests**

```python
def test_counting_answer_matches_text(): ...           # re-count in the test helper
def test_counting_is_deterministic(): ...
def test_counting_log_uniform_spread(): ...            # 0.2 < frac(<=10) < 0.5 and max > 500
def test_paraphrase_groups_share_answer_and_group(): ...

def test_long_states_hit_token_range_and_keep_answers(tok):
    out = make_long_states(TD_EXAMPLES, (1000, 4000), tok, seed=0)
    assert all(1000 <= len(tok(e.state).input_ids) <= 4000 for e in out)
    assert [[qq.answer for qq in e.questions] for e in out] == [[qq.answer for qq in e.questions] for e in TD_EXAMPLES]

def test_definition_swap_moves_gold_with_definition():
    ex = make_definition_swaps([DEF_EXAMPLE], seed=0)[0]
    qq = ex.questions[0]
    assert qq.definitions[qq.answer] == DEF_EXAMPLE.questions[0].definitions[DEF_EXAMPLE.questions[0].answer]
    assert qq.options[qq.answer] != DEF_EXAMPLE.questions[0].options[DEF_EXAMPLE.questions[0].answer]
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Paraphrase uses about 10 fixed templates. Long-state noise comes from fixed template pools seeded by `seed`. Swaps use derangements, so no definition stays with its own name.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat: synthetic counting, paraphrase, long-state and definition-swap data`.

### Task 5: Mixture, splits and JSONL storage

**Files:**
- Create: `er/data/mixture.py`
- Test: `tests/test_mixture.py`

**Interfaces:**
- Consumes: `load_source`, `FAMILY`, the synth generators.
- Produces:
  - `build_splits(sources: dict[str, Iterable[DecisionExample]], seed: int, train_cap: int = 300_000, val_n: int = 5_000, calib_n: int = 5_000, test_n: int = 10_000, exclude_families: set[str] = {"typed_decisions"}) -> dict[str, list[DecisionExample]]`: equal-weighted by family; sets `split` on each example.
  - `save_jsonl(examples, path)` and `load_jsonl(path) -> list[DecisionExample]`.
  - CLI `uv run python -m er.data.mixture --out data/processed` writes:
    - `train/val/calib/test.jsonl`: the zero-shot mix.
    - `td_train.jsonl`, `td_test.jsonl`: typed-decisions as published.
    - `td_long_test.jsonl`, `td_defswap_test.jsonl`: from `td_test` via Task 4.

- [ ] **Step 1: Write failing tests** (in-memory sources, offline)

```python
def test_splits_disjoint_by_state_and_group(): ...
def test_train_cap_respected(): ...
def test_family_balance(): ...                     # within ±5% of 1/n_families
def test_typed_decisions_never_in_zero_shot_mix():
    s = build_splits({"typed_decisions": TD_FAKE, "boolq": BQ_FAKE}, seed=0, train_cap=50, val_n=5, calib_n=5, test_n=5)
    assert all(e.source != "typed_decisions" for split in s.values() for e in split)
def test_jsonl_roundtrip_sets_split(tmp_path): ...
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Run the CLI for real. Expected: all files written and a per-family count table printed. Check `du -sh data/` stays under 10 GB, then delete raw caches.
- [ ] **Step 6:** Commit `feat: data mixture and splits` (code only).

### Task 6: Backbone with LoRA and option pooling

**Files:**
- Create: `er/model/backbone.py`
- Test: `tests/test_backbone.py`

**Interfaces:**
- Produces:
  - `class Backbone(nn.Module)`: `__init__(name: str = "Qwen/Qwen3-0.6B", lora_rank: int = 16, config_override: dict | None = None)`. `forward(input_ids, attention_mask) -> Tensor[B,L,d]`. Property `d: int`.
  - `pool_options(H: Tensor[B,L,d], spans: list[list[tuple[int,int]]]) -> tuple[Tensor[B,N_max,d], BoolTensor[B,N_max]]`: mean over each span; the mask is True for real options.

- [ ] **Step 1: Write failing tests** (tiny config: hidden 64, 2 layers)

```python
def test_pool_matches_manual_mean(): ...
def test_pool_pads_mixed_option_counts(): ...     # shape (2,3,4), mask [[T,T,T],[T,T,F]], padded row zeros
def test_only_lora_params_trainable(tiny_backbone): ...
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement with `AutoModel` and `peft.LoraConfig(target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat: backbone with LoRA and option pooling`.

### Task 7: Collation, losses, single-pass baseline and training loop (M0)

**Files:**
- Create: `er/train/collate.py`, `er/model/losses.py`, `er/model/baseline.py`, `er/train/loop.py`
- Test: `tests/test_collate.py`, `tests/test_losses.py`, `tests/test_baseline.py`, `tests/test_loop.py`

**Interfaces:**
- Consumes: `encode`, `Backbone`, `pool_options`, `pick_device`.
- Produces:
  - `@dataclass Batch(input_ids, attention_mask, option_spans: list[list[tuple[int,int]]], option_qidx: LongTensor[B,N_max], number_pos: list[list[int | None]], targets: Tensor[B,N_max], q_mask: BoolTensor[B,Q_max], kinds: list[list[str]], group_ids: list[str | None])`.
    - `option_qidx` is −1 for padded slots.
    - `targets` holds per-option target probabilities: one-hot from `answer`, or `soft` when present.
  - `collate(examples, tokenizer, max_len=2048) -> Batch`: right-pads.
  - `group_batches(examples, batch_size, seed) -> list[list[DecisionExample]]`: keeps each paraphrase `group_id` in one batch.
  - `target_ce(logits: Tensor[B,N_max], targets, option_qidx) -> Tensor`: masked softmax **within each question's options**, cross-entropy against `targets`, averaged over real questions. In `er/model/losses.py`.
  - `class SinglePassModel(nn.Module)`: `__init__(backbone)`. `forward(batch) -> Tensor[B,N_max]` returns option logits (linear d→1), padded = `-inf`. `loss(batch) = target_ce(...)`. `integer` questions are skipped until Task 14.
  - `@dataclass TrainConfig(lr=2e-4, batch_size=8, grad_accum=4, epochs=1, max_len=2048, seed=0, out_dir="checkpoints/run", log_every=50, dtype="bfloat16", init_from: str | None = None)`. `init_from` loads a checkpoint before training, for the fine-tuned track.
  - `train(model, cfg, train_ds, val_ds, tokenizer) -> Path`: AdamW over trainable params; batches from `group_batches`; saves the best checkpoint by val loss.
  - Helper `per_question_probs(logits, option_qidx) -> list[list[np.ndarray]]`.

- [ ] **Step 1: Write failing tests**

```python
def test_collate_pads_and_keeps_spans(tok): ...
def test_collate_uses_soft_targets_when_present(tok): ...         # targets row equals soft list
def test_target_ce_softmax_is_per_question():
    logits = torch.tensor([[2.0, 0.0, 5.0, 5.0]]); qidx = torch.tensor([[0, 0, 1, 1]])
    tgt = torch.tensor([[1.0, 0.0, 0.5, 0.5]])
    expected = (F.cross_entropy(torch.tensor([[2.0, 0.0]]), torch.tensor([0])) + math.log(2)) / 2
    assert target_ce(logits, tgt, qidx).item() == pytest.approx(expected.item(), rel=1e-5)
def test_baseline_padded_options_get_minus_inf(tiny_backbone, tiny_batch_mixed): ...
def test_group_batches_keep_groups_together(): ...
def test_train_overfits_tiny_set(tiny_backbone, eight_examples, tok, tmp_path): ...  # loss < 0.1 after 60 epochs, lr 1e-2, float32
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Add `uv run python -m er.train.loop --bench` to print tokens/s on the real backbone. Record it in `results/throughput.md`. If 300k examples would exceed ~24 h, lower `train_cap` and note the value there; all later runs use it.
- [ ] **Step 6:** Commit `feat: baseline model, losses and training loop`.

### Task 8: Metrics, comparators and eval harness (M0 complete)

**Files:**
- Create: `er/eval/metrics.py`, `eval/zero_shot.py`, `eval/laya_runner.py`, `eval/speed.py`, `eval/run_all.py`
- Test: `tests/test_metrics.py`, `tests/test_zero_shot.py`, `tests/test_laya_runner.py`, `tests/test_speed.py`

**Interfaces:**
- Metrics, over per-question predictions:
  - `accuracy(pred_idx, gold_idx) -> float`.
  - `soft_accuracy(pred_probs: list[np.ndarray], gold_probs: list[np.ndarray]) -> float`: **implement exactly as defined on the typed-decisions dataset card / its eval YAML.** Quote the definition in the docstring.
  - `ece(prob, correct, n_bins=15)`, `brier(...)`: use the card's definitions when they differ from the standard ones; record which in the docstring.
  - `paraphrase_consistency(pred, group_ids)`.
  - `escalate_precision(escalate, correct)`: NaN if none escalated.
  - `definition_follow_rate(pred_idx, gold_idx_after_swap) -> float`.
- Comparators, all producing `Prediction(probs: dict[qid, np.ndarray], ms: float, input_tokens: int)` per example:
  - `eval/zero_shot.py`: `predict(ex, model, tokenizer) -> Prediction`. Qwen3-1.7B, summed log-prob of each option's name tokens after the prompt, softmax within each question. `integer` → n/a.
  - `eval/laya_runner.py`: `predict(ex) -> Prediction`. Loads `convaiinnovations/laya` per its model card's official usage, with the version pinned in `results/versions.md`. Maps our `Question` kinds to its typed API. Records `truncated: bool` when input exceeds its 512-token limit.
- `eval/speed.py --model {baseline,race,laya} [--urgency PRESET] --set td_test`: batch 1, 10 warm-up runs, then median and p90 ms per state over 100 states. Also mean input tokens per state. Writes `results/speed_<model>_<urgency>.json`.
- `eval/run_all.py --model {baseline,race,zeroshot,laya} --ckpt PATH --set {test,td_test,td_long_test,td_defswap_test} [--track {zeroshot,finetuned}] [--ablation NAME] [--urgency PRESET] --seed 0`:
  - writes `results/<set>/<model>_<track>_<ablation>_<urgency>.json`
  - appends a row to `results/summary.md`
  - adds static rows for Jev's and Laya's card-reported numbers on `td_test`, clearly marked "reported".

- [ ] **Step 1: Write failing tests**

```python
def test_ece_perfectly_calibrated_is_zero(): ...
def test_ece_overconfident(): ...                       # 0.9 × 10 with 5 correct → 0.4
def test_brier(): ...
def test_soft_accuracy_matches_card_example(): ...     # hand example built from the card's written definition
def test_consistency_ignores_singletons(): ...
def test_escalate_precision_nan_when_none(): ...
def test_definition_follow_rate(): ...
def test_zero_shot_probs_sum_to_one_per_question(tiny_causal_lm, tok): ...
def test_laya_adapter_maps_kinds(monkeypatch): ...     # stub the Laya call; boolean/choice/score requests built correctly; truncated flag set for >512 tokens
def test_speed_reports_median_and_tokens(monkeypatch): ...   # stub predict with fixed sleep → median ≈ sleep
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Read the typed-decisions dataset card first and copy its metric definitions.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** **M0 run.**
  - Train the baseline on `train.jsonl`.
  - Run `run_all.py` for `baseline`, `zeroshot` and `laya` on `test`, `td_test`, `td_long_test` and `td_defswap_test`.
  - Run `speed.py` for `baseline` and `laya`.
  - Expected: all result files exist. **Sanity check:** our Laya zero-shot accuracy on `td_test` should be near the reported 0.362. If it is off by more than 0.05, investigate the adapter before going on.
- [ ] **Step 6:** Commit `feat: metrics, comparators, eval harness, M0 results` (include `results/`).

### Task 9: Evidence Cell and race model with deep supervision

**Files:**
- Create: `er/model/evidence_cell.py`
- Test: `tests/test_evidence_cell.py`

**Interfaces:**
- Consumes: `Backbone`, `pool_options`, `Batch`, `target_ce`.
- Produces:
  - `class EvidenceCell(nn.Module)`: `__init__(d: int, n_layers: int = 2, n_heads: int = 16, n_mem: int = 8, max_questions: int = 16)`.
    - `step(state: Tensor[B,S,d], H, H_mask, opt_mask) -> tuple[Tensor[B,S,d], Tensor[B,N_max]]` returns the new state and the evidence increment `e`, with padded slots at 0.
    - State layout: `[N_max option slots | n_mem memory slots | 1 state slot]`.
    - Option slots get a learned question-id embedding (`option_qidx`), so slots know which question they belong to.
  - `@dataclass RaceOutput(A: Tensor[T,B,N_max], e: Tensor[T,B,N_max], opt_mask, option_qidx, pooled: Tensor[B,d])`. `A` is the cumulative sum of `e`; padded entries are `-inf`.
  - `class EvidenceRaceModel(nn.Module)`: `__init__(backbone, cell, t_max: int = 8, lam: float = 0.01, commit_margin: float = 2.0, beta: float = 0.5)`. `forward(batch, t_max: int | None = None) -> RaceOutput`. `loss(batch) -> Tensor`.
- Loss:

```
w_t = t / sum_{s=1..T} s
L_ce = sum_t w_t * target_ce(A_t, targets, option_qidx)
L_commit = lam * mean over (t, b, question q) where argmax_q(A_{t-1}) == gold_q and margin_q(A_{t-1}) >= commit_margin of sum_{i in q} |e_t,i|
loss = L_ce + L_commit (+ beta * consistency, Task 10)
```

- [ ] **Step 1: Write failing tests** (tiny backbone, d = 64, n_heads = 4)

```python
def test_race_output_shapes(tiny_race, tiny_batch_mixed): ...              # A.shape[:2] == (T, B); padded slots -inf
def test_params_independent_of_t_max(tiny_race): ...
def test_A_is_cumsum_of_e(tiny_race, tiny_batch): ...
def test_deep_supervision_matches_formula(tiny_race, tiny_batch): ...      # stub e to constants, lam=0
def test_padded_options_zero_probability(tiny_race, tiny_batch_mixed): ...
def test_questions_do_not_leak_probability(tiny_race, two_question_batch):
    out = tiny_race(two_question_batch, t_max=3)
    for q in (0, 1):
        m = out.option_qidx[0] == q
        assert out.A[-1, 0, m].softmax(-1).sum() == pytest.approx(1.0)
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Each layer is pre-norm: self-attention over the state, cross-attention into H (key-padding mask), then MLP. Evidence head is `Linear(d, 1)` on option slots.
- [ ] **Step 4:** Run the tests, plus the Task 7 overfit test parametrised with `EvidenceRaceModel`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: evidence cell and race model`.

### Task 10: Paraphrase consistency loss

**Files:**
- Modify: `er/model/losses.py`, `er/model/evidence_cell.py`, `er/model/baseline.py`
- Test: `tests/test_losses.py`

**Interfaces:**
- Produces: `consistency_kl(logits: Tensor[B,N_max], option_qidx, group_ids: list[str | None]) -> Tensor`. Mean symmetric KL between same-group rows, per matching question; 0 if there are no pairs. Both models add `beta * consistency_kl(final_logits)`; `beta = 0` disables it.

- [ ] **Step 1: Write failing tests**

```python
def test_consistency_zero_for_identical_rows(): ...
def test_consistency_positive_for_disagreeing_pair(): ...
def test_consistency_ignores_none_groups(): ...       # all None → exactly 0
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full test suite. Expected: PASS.
- [ ] **Step 5:** Commit `feat: paraphrase consistency loss`.

### Task 11: Threshold inference, urgency, conflict and escalate

**Files:**
- Create: `er/infer/decide.py`
- Test: `tests/test_decide.py`

**Interfaces:**
- Consumes: `EvidenceRaceModel` (backbone once, then `cell.step` one step at a time), `encode`.
- Produces:
  - `URGENCY = {"careful": 0.0, "balanced": 0.15, "fast": 0.4}`.
  - `@dataclass Decision(qid: str, answer: int, probabilities: list[float], probability: float, steps: int, escalate: bool, conflict: float, expected_level: float | None)`. `expected_level` = Σ p_k·k for `score` questions only.
  - `threshold(t, b0, u) -> float` = `b0 * (1 - u) ** t`.
  - `conflict_score(A_q: Tensor[n], b0) -> float` = `0.5 * (1 - min(margin / b0, 1)) + 0.5 * entropy(softmax(A_q)) / log(n)`, over real options. 0 when n = 1.
  - `decide(model, ex, tokenizer, urgency: str | float = "balanced", b0: float = 3.0, t_cap: int = 8, escalate_tau: float = 0.5) -> list[Decision]`, one per question.
    - Each question stops independently at its first t with `margin_q(A_t) >= threshold(t, b0, u)`. A finished question's accumulators freeze.
    - The loop ends when all questions have stopped or `t_cap` is reached.
    - Unresolved at `t_cap` → `escalate = conflict > escalate_tau`.
  - `decide_batch(model, examples, tokenizer, **same) -> list[list[Decision]]`.
  - `calibrate_b0(model, val, tokenizer, baseline_ms_per_state: float, grid=np.linspace(0.5, 8, 16)) -> float`: the largest b0 whose `balanced` median latency is ≤ baseline.
  - `float` urgency outside `[0, 1)` → `ValueError`.

- [ ] **Step 1: Write failing tests** with a stub model emitting scripted `e`:

```python
def test_stops_when_margin_crosses(): ...                      # e=[[1,0]]*3, b0=2, careful → steps == 2
def test_fast_stops_no_later_than_careful(): ...
def test_escalates_when_never_resolves(): ...                   # e=[[0.1,0.1]]*8 → steps 8, escalate
def test_threshold_formula(): ...                               # threshold(2, 4, 0.5) == 1.0
def test_conflict_ignores_padded_options(): ...
def test_questions_stop_independently():
    ds = decide(stub_two_questions_fast_and_slow, ex2, tok, "careful", b0=2.0)
    assert ds[0].steps < ds[1].steps
def test_expected_level_for_score(): ...                        # probs [0.5,0.5,0,0] → 0.5
def test_decide_batch_matches_single(): ...
def test_bad_urgency_rejected(): ...
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat: threshold inference with urgency and escalate`.

### Task 12: M1 go/no-go gate

**Files:**
- Modify: `eval/run_all.py`, `eval/speed.py` (wire `--model race`, urgency sweep, `calibrate_b0`)
- Create: `results/M1_gate.md`

- [ ] **Step 1:** Train `EvidenceRaceModel` with the same data, seed and config as the M0 baseline (zero-shot track).
- [ ] **Step 2:** Run `calibrate_b0` against the baseline. Then run `run_all.py --model race` at each urgency preset on all four sets, and `speed.py --model race` at each preset.
- [ ] **Step 3:** Plot accuracy vs ms/state across `u ∈ {0, 0.05, …, 0.5}` to `results/urgency_curve.png`, with the baseline and Laya as points.
- [ ] **Step 4:** Write `results/M1_gate.md` with two parts:
  - **(a) Gate rule (spec §9):** race (`balanced`) beats the baseline on ≥ 2 of {accuracy, ECE, paraphrase consistency, ANLI R3 accuracy} at ≤ baseline latency.
  - **(b) Competitive check, reported not gated:** zero-shot `td_test` accuracy and soft accuracy against Laya zero-shot (ours rerun and reported 0.362) and the majority baseline 0.461; `td_long_test` and `td_defswap_test` against Laya; ms/state and tokens/state against Laya.
  - State pass or fail plainly.
- [ ] **Step 5:** Commit `results: M1 gate`. **If the gate fails, stop and report to the user before any further task.**

### Task 13: Confidence head (M2)

**Files:**
- Create: `er/model/confidence.py`
- Modify: `er/infer/decide.py` (optional `conf_head` replaces `probability`), `eval/run_all.py` (`--ablation raw_softmax`)
- Test: `tests/test_confidence.py`

**Interfaces:**
- Produces:
  - `trajectory_features(A_q: Tensor[T,n], steps: int, pooled: Tensor[d], kind: str) -> Tensor[F]`. Features: final margin; per-step margins padded to T_max with the last value; entropy and conflict at stop; steps / T_max; a one-hot of the kind; `pooled.detach()`.
  - `class ConfidenceHead(nn.Module)`: `__init__(n_features, hidden=256)`; `forward(f) -> Tensor` returns values in (0,1).
  - `train_confidence(race_model, calib, tokenizer, epochs=5) -> ConfidenceHead`: the race model is frozen; the target is whether each question's decision was correct. Any example with `split != "calib"` raises `ValueError`.

- [ ] **Step 1: Write failing tests**

```python
def test_features_fixed_length_regardless_of_steps(): ...
def test_head_outputs_probabilities(): ...
def test_head_learns_separable_signal(): ...       # AUC > 0.9 on synthetic data
def test_train_confidence_rejects_non_calib(): ...
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Train the head on `calib`. Evaluate with and without `raw_softmax` on `test` and `td_test`. Expected: ECE with the head < ECE raw, and < baseline ECE. Report `td_test` ECE/Brier next to Jev's reported 0.144/0.148.
- [ ] **Step 6:** Tune `escalate_tau` on val and report escalate precision.
- [ ] **Step 7:** Commit `feat: confidence head and M2 calibration results`.

### Task 14: Number head and memory-slot counting (M3)

**Files:**
- Create: `er/model/number_head.py`
- Modify: `er/model/evidence_cell.py`, `er/model/baseline.py`, `er/infer/decide.py`, `eval/run_all.py`
- Test: `tests/test_number_head.py`

**Interfaces:**
- Produces:
  - `soft_target(n: int, max_n: int = 1000, sigma: float = 0.15) -> Tensor[max_n+1]`: Gaussian in `log(k+1)` space centred on `log(n+1)`, sums to 1.
  - `class NumberHead(nn.Module)`: `__init__(d, max_n=1000, n_units=64)`. Log-spaced log-Gaussian tuned units plus a learned readout. `forward(v: Tensor[B,d]) -> Tensor[B,max_n+1]`.
  - Race model: for `integer` questions, `v` = mean of the memory slots plus the state slot at each step. Their margin is the top-1/top-2 integer-logit margin under the same threshold rule. Loss is deep-supervised cross-entropy against `soft_target`.
  - Baseline: `NumberHead` on the hidden state at `number_pos`.
  - `Decision.answer` holds the integer for `integer` questions.
- Fallback (spec §5.5): `--integer_as_choice` treats counts as `choice` over 8 candidate integers; report both if the number head loses.

- [ ] **Step 1: Write failing tests**

```python
def test_soft_target_peaks_at_n_and_sums_to_one(): ...
def test_soft_target_handles_zero_and_max(): ...
def test_number_head_shape(): ...                               # (3, 1001)
def test_race_model_handles_mixed_integer_and_choice_batch(): ...  # finite loss, backward OK
def test_decide_integer_returns_int(): ...
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full test suite. Expected: PASS.
- [ ] **Step 5:** Retrain baseline and race with integer data. Plot exact-match accuracy vs true count (log-binned) for baseline, race and race `no_mem` to `results/counting_curve.png`.
- [ ] **Step 6:** Commit `feat: number head and M3 counting results`.

### Task 15: Fine-tuned track on typed-decisions

**Files:**
- Modify: `eval/run_all.py` (`--track finetuned` loads the fine-tuned checkpoint)
- Create: `results/typed_decisions.md`

- [ ] **Step 1:** Write a failing test `tests/test_run_all.py::test_finetuned_track_requires_td_checkpoint`: `--track finetuned` without a checkpoint whose config records `trained_on` containing `td_train` exits non-zero. Run it. Expected: FAIL.
- [ ] **Step 2:** Have `train()` save `trained_on: list[str]` in the checkpoint config, and add the check. Run the test. Expected: PASS.
- [ ] **Step 3:** Fine-tune baseline and race from their zero-shot checkpoints (`init_from`) on `td_train.jsonl` only, holding out 10% as val. Retrain the confidence head on that held-out part.
- [ ] **Step 4:** Evaluate on `td_test`, `td_long_test` and `td_defswap_test`. Write `results/typed_decisions.md` with one table per track: ours (each urgency), baseline, Laya (rerun + reported), Jev (reported), majority 0.461, random 0.318. Columns: accuracy, soft accuracy, Brier, ECE, ms/state, tokens/state, Laya truncation rate on long. Add a note that gold labels are teacher-model agreement.
- [ ] **Step 5:** Commit `results: typed-decisions zero-shot and fine-tuned tracks`.

### Task 16: Ablation table and token-cost reference

**Files:**
- Modify: `eval/run_all.py` (`--ablation` ∈ {`none`, `no_loop` (t_max = 1), `no_mem`, `raw_softmax`, `no_consistency` (beta = 0, retrain), `no_urgency` (u = 0)})
- Create: `results/ablations.md`, `results/token_cost.md`

- [ ] **Step 1:** Write a failing test `tests/test_run_all.py::test_unknown_ablation_rejected` (`--ablation bogus` exits non-zero). Run it. Expected: FAIL.
- [ ] **Step 2:** Implement the flag validation. Run the test. Expected: PASS.
- [ ] **Step 3:** Run every ablation on `test` and `td_test` (zero-shot track), seed 0. Write `results/ablations.md`: one row per ablation, with columns accuracy, soft accuracy, ECE, Brier, consistency, ANLI R3, counting exact-match, definition-follow rate, mean steps and ms/state.
- [ ] **Step 4:** Token-cost reference: on 50 `td_test` states, have Qwen3-1.7B answer all 5 questions with chain-of-thought. Record total generated + input tokens per state against ours, Laya and the baseline (input only, 0 generated). Write `results/token_cost.md`.
- [ ] **Step 5:** Commit `results: ablations and token cost`.

### Task 17: Matched-escalation comparison against confidence thresholding

Added 2026-12-06 at the user's request. Question it answers: a single-pass model (Jev-style) can also
escalate by thresholding its confidence, so does the race's escalation do better **at the same escalation
rate**? This is the paper's escalation claim; if it fails, the claim is dropped, not reworded.

**Files:**
- Create: `er/eval/escalation.py`, `eval/escalation_compare.py`, `results/escalation.md`
- Modify: `eval/run_all.py` (write per-question predictions next to each result JSON)
- Test: `tests/test_escalation.py`

**Interfaces:**
- `run_all` writes `results/<set>/<name>.preds.jsonl`: one line per option question,
  `{"i": state index, "qid", "correct": 0|1, "confidence": max prob, "escalate": bool | null, "steps": int | null}`.
- `match_threshold(conf: ndarray, rate: float) -> ndarray[bool]`: escalate the `round(rate * n)` lowest-confidence
  items (stable order on ties).
- `selective_metrics(correct, escalate) -> {"escalate_rate", "automated_error", "automated_accuracy",
  "escalate_precision"}`; `escalate_precision` = share of escalated items the model got wrong.
- `aurc(correct, conf) -> float`: area under the risk-coverage curve (lower is better).
- `paired_bootstrap(a: ndarray, b: ndarray, n=2000, seed=0) -> (mean_diff, lo95, hi95)` over items.
- `compare(race_preds, ref_preds) -> dict`: aligns on (i, qid); the reference escalates at the race's own rate via
  `match_threshold`; reports both sides' `selective_metrics`, AURC, and bootstrap CIs on the differences in
  automated error and escalate precision.

- [ ] **Step 1:** Failing tests: thresholding hits the exact rate; tie order stable; selective metrics on a hand case;
  AURC of a perfect ranker < AURC of a reversed ranker; bootstrap CI contains the true difference on a constant
  shift; `compare` aligns by (i, qid) and raises on mismatched item sets.
- [ ] **Step 2:** Implement. Run tests. Expected: PASS.
- [ ] **Step 3:** After Tasks 12–15: run `eval/escalation_compare.py` for race (`balanced`, with confidence head) vs
  (a) our single-pass baseline + threshold and (b) Laya fine-tuned + threshold, on `test`, `td_test`, `td_long_test`.
  Also sweep a common grid of escalation rates (5–40%) and plot automated error vs escalation rate for all three to
  `results/escalation_curve.png`.
- [ ] **Step 4:** Write `results/escalation.md`. The claim holds only if race's automated error is lower than both
  references at the matched rate with the 95% CI excluding 0 on `td_test` (or `test` for the zero-shot track).
  State held / not held plainly.
- [ ] **Step 5:** Commit `results: matched-escalation comparison`.

### Task 18: v3 data fixes and retrain (after Tasks 12–17)

Decided 2026-12-07: race trains on the same v2 data as the baseline so the M1 gate isolates architecture. Afterwards:

- [ ] Definition-swap augmentation: in training, randomly rename options while keeping definitions, so answers must come from definitions (targets td_defswap 0.263).
- [ ] Raise NLI and bool_qa share in the mixture (Laya leads there: 0.98 / 0.87 vs 0.80 / 0.77 at step 4000).
- [ ] Add a sentiment family (training currently has none; SST-2 is eval-only) from a license-clean source, e.g. amazon_polarity (Apache 2.0) or yelp_polarity, plus 3-class sentiment if a clean one exists. Unseen fin_sentiment baseline 0.385 vs Laya 0.708.
- [ ] Add spam / unwanted-message detection from a license-clean source (unseen SMS spam: baseline recall 0.007 vs Laya 0.966).
- [ ] Never train on `unseen.jsonl` sources (sciq, openbookqa, scitail, fin_sentiment, sms_spam); they stay the held-out comparison. Check every new source's license before download; NC or unknown = eval only.
- [ ] Rebuild data as v3, retrain baseline and race, rerun Task 12 gate, the Laya comparison and the unseen comparison.

### Task 19: Speed — clean benchmark and MLX port (after race training ends)

Decided 2026-12-07. Short-input latency: baseline 77–93 ms vs Laya 18–26 ms (PyTorch MPS, measured under training
load); laya-mlx reports 7–14 ms on M3 Max. Eval currently runs fp32 with unmerged LoRA. A quick A/B under training
load gave identical argmax (60/60) for bf16 + merged LoRA but timing noise (51–74 ms) too large to conclude.
Run everything here with the GPU idle (no training, no other eval).

**Files:**
- Create: `er/infer/export.py` (merge LoRA, save plain weights), `er/mlx/` (MLX model + heads), `eval/speed_compare.py`, `results/speed.md`
- Test: `tests/test_export.py`, `tests/test_mlx_parity.py` (skipped when `mlx` is not installed)

**Interfaces:**
- `merge_for_inference(net) -> nn.Module`: LoRA merged into base weights, eval mode; outputs equal to the unmerged net (fp32, atol 1e-4).
- `export_mlx(ckpt_dir, out_dir, bits: int | None = None)`: writes MLX weights (Qwen3 backbone via mlx-lm + our heads/cell), optional 4/8-bit quantization of the backbone only.
- `MlxPredictor(out_dir).predict(ex) -> Prediction`: same `Prediction` contract as `predict_baseline` / `predict_race` (race: urgency, b0, step cap honoured).
- `eval/speed_compare.py --sets test,unseen,td_test --n 300`: median and p95 ms per state, tokens, and accuracy for each runtime variant; writes `results/speed.md`.

- [ ] **Step 1:** Failing tests: merged vs unmerged outputs match; MLX vs PyTorch fp32 parity on 20 fixed examples (argmax identical, max abs prob diff < 0.02 for bf16, < 0.05 for 8-bit); 4-bit reported, not gated.
- [ ] **Step 2:** Ask the user before installing `mlx` / `mlx-lm` (new dependency download). Implement export + MLX predictor. Tests PASS.
- [ ] **Step 3:** Clean benchmark, GPU idle, same 300 examples per set, warm-up 10: PyTorch fp32 (current) / PyTorch bf16 + merged / MLX bf16 / MLX 8-bit / MLX 4-bit, for baseline and race (urgency presets), and Laya (PyTorch) for reference. Record accuracy next to every speed so no variant trades accuracy silently.
- [ ] **Step 4:** Prefix reuse: measure repeated-question-set latency with the questions-first KV prefix cached (state tokens only per call).
- [ ] **Step 5:** If MLX short-input median is still > Laya PyTorch median, write up layer truncation (first 16–18 of 28 layers + short fine-tune) as a follow-up; do not start it without the user.
- [ ] **Step 6:** Write `results/speed.md` (table + one-line verdict vs Laya and laya-mlx's reported numbers, clearly marked as reported, not measured by us). Commit `results: speed benchmark and MLX runtime`.
