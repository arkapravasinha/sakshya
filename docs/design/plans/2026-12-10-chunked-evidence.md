# Chunked Evidence Reading Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Each race step reads a new chunk of the state, so the evidence race gets new information each step.

**Architecture:**
- The backbone still runs once.
- Option slots start from the option lines in the question block. The backbone is causal, so these lines have not seen the state.
- At step t the cell cross-attends only to the question block plus state chunk t.
- A `chunked` flag on `EvidenceRaceModel` is saved in the checkpoint config, so every loader rebuilds the same model.

**Tech Stack:** PyTorch, transformers, peft, pytest.

**Spec:** `docs/design/specs/2026-12-10-chunked-evidence-design.md`

## Global Constraints

- The non-chunked path is byte-for-byte unchanged when `chunked=False`. The old checkpoints (race_v2, race_td) must still evaluate identically.
- No step-t computation may see state tokens after chunk t.
- `typed-decisions` stays out of the training mix. The unseen sets are never trained on.

## Review Focus

1. A state shorter than T tokens: empty chunks must not produce NaN. The cell still sees the question block.
2. A truncated long state, with the ellipsis in the middle: the state range must still be correct.
3. A batch whose rows have different prefix lengths: the masks are per row.
4. Integer questions in a chunked model: unchanged behaviour, with no crash.
5. Paraphrase groups and the consistency KL with chunked A: unchanged.

---

### Task 1: Encode the question-block option spans and the state token range

**Files:**
- Modify: `er/data/template.py` (`Encoded`, `_render_prefix`, `encode`)
- Modify: `er/train/collate.py` (`Batch`, `collate`)
- Test: `tests/test_template.py`, `tests/test_collate_chunks.py`

**Interfaces:**
- Produces: `Encoded.prefix_option_spans: list[tuple[int, int]]`, in the same order as `option_spans`; each covers `(k) name[: definition]` and lies wholly inside `[0, prefix_len)`.
- Produces: `Encoded.state_range: tuple[int, int]`, the token span of the (possibly truncated) state text.
- Produces: `Batch.prefix_option_spans: list[list[tuple[int, int]]]`, `Batch.state_range: list[tuple[int, int]]`, `Batch.prefix_len: list[int]`.

- [ ] **Step 1:** Write the failing tests:
  - `test_prefix_option_spans_inside_question_block`: decoded span text contains the option name and its definition, and `end <= prefix_len`.
  - `test_state_range_decodes_to_state`: decoded `ids[s:e]` stripped equals the state.
  - `test_state_range_on_truncated_state`: the range lies before the first answer-list option span, and its length is at least 1.
  - `test_collate_carries_chunk_fields`.
- [ ] **Step 2:** Run `uv run pytest tests/test_template.py tests/test_collate_chunks.py -q`. Expected: FAIL (attribute missing).
- [ ] **Step 3:** Implement. Track option char spans in `_render_prefix` the same way `_render_suffix` does. Track the state's char span in `_render_suffix`, then map both to tokens with `_char_to_token_span`. For an empty state, use `(start, start)`.
- [ ] **Step 4:** Run the tests and the full suite. Expected: PASS.
- [ ] **Step 5:** Commit `data: question-block option spans and state token range`.

### Task 2: Chunk visibility masks

**Files:**
- Create: `er/model/chunks.py`
- Test: `tests/test_chunks.py`

**Interfaces:**
- Produces: `chunk_masks(attention_mask: Tensor(B,L), prefix_len: list[int], state_range: list[tuple[int,int]], T: int) -> Tensor(T,B,L) bool`. True means visible at step t: every prefix token, plus the tokens of state chunk t. Chunks are `torch.tensor_split` of the state range into T parts.

- [ ] **Step 1:** Write the failing tests:
  - `test_chunks_partition_state`: the union over t equals the state range, and the chunks are disjoint.
  - `test_prefix_visible_every_step`.
  - `test_nothing_after_state_visible`.
  - `test_short_state_empty_chunks_keep_prefix`: state of 3 tokens with T=8.
  - `test_rows_with_different_prefix_len`.
- [ ] **Step 2:** Run and verify FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Verify PASS.
- [ ] **Step 5:** Commit `model: per-step chunk visibility masks`.

### Task 3: Chunked race in the model and in inference

**Files:**
- Modify: `er/model/evidence_cell.py` (`EvidenceRaceModel.__init__(..., chunked: bool = False)`, new `race_inputs(batch, H, T) -> (O, masks|None)`, `forward`)
- Modify: `er/infer/decide.py` (`_race` uses `model.race_inputs`)
- Test: `tests/test_evidence_cell.py`, `tests/test_decide.py`

**Interfaces:**
- Consumes: Task 1 Batch fields, Task 2 `chunk_masks`.
- Produces: `EvidenceRaceModel.chunked: bool`. With `chunked=True`, option slots pool from `prefix_option_spans`, and step t passes `masks[t]` as the cross-attention mask. Beyond T steps, the mask of the last chunk repeats.

- [ ] **Step 1:** Write the failing tests:
  - `test_chunked_step1_ignores_later_chunks`: two examples share the first half of the state and differ in the second half, so e_1 must be equal and e_T must differ.
  - `test_chunked_unchunked_default_unchanged`: `chunked=False` gives the same A as before.
  - `test_chunked_loss_backprops`.
  - `test_decide_runs_chunked`.
  - `test_chunked_integer_question`.
- [ ] **Step 2:** Run and verify FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full suite. Expected: PASS.
- [ ] **Step 5:** Commit `model: chunked evidence reading (option slots from question block, step t reads chunk t)`.

### Task 4: Persist the flag and use it in every loader

**Files:**
- Modify: `er/train/loop.py` (`TrainConfig.model_kw: dict`)
- Modify: `er/train/run.py` (`--chunked`; new `model_kw_from_ckpt(ckpt) -> dict`)
- Modify: `eval/run_all.py`, `eval/calibrate.py`, `er/model/confidence.py`, `scripts/diag/loop_diag.py`
- Test: `tests/test_run.py`, `tests/test_run_all.py`

**Interfaces:**
- Produces: `model_kw_from_ckpt(ckpt: str | None) -> dict`. Returns `{"chunked": True}` when the checkpoint's config.json has `model_kw.chunked`, otherwise `{}`.

- [ ] **Step 1:** Write the failing tests:
  - `test_model_kw_from_ckpt_reads_chunked`.
  - `test_model_kw_from_ckpt_old_config_empty`.
  - `test_make_predictor_builds_chunked`, using a tmp checkpoint with a tiny model or a monkeypatched `build_model`.
- [ ] **Step 2:** Run and verify FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full suite. Expected: PASS.
- [ ] **Step 5:** Commit `train/eval: persist chunked flag; loaders rebuild the same model`.

### Task 5: Smoke test, then launch warm-start training

- [ ] **Step 1:** Run a 30-step smoke test: `er.train.run --model race --chunked --init_from checkpoints/race_v2 --out checkpoints/race_chunk_smoke --max_steps 30 --stable --warmup 10 --lr 1e-4`. Expected: finite loss and grad_norm, no skips storm.
- [ ] **Step 2:** Launch the full run: `--out checkpoints/race_chunk --init_from checkpoints/race_v2 --lr 1e-4 --warmup 200 --lr_min_ratio 0.1 --beta2 0.95 --stable --eval_every 500 --max_steps 4000`.
- [ ] **Step 3:** After training, run `loop_diag.py` on race_chunk, then the M1 gate, ablations, unseen sets and the td fine-tune. Write `results/chunked.md`.
