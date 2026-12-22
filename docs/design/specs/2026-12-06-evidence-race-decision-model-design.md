# Evidence Race Decision Model — Design

Date: 2026-12-06
Status: approved 2026-12-06 (Jev API access and final name still open; defaults: own public benchmark, placeholder name)
Working name: **EvidenceRace** (model id `er-0.6b`). Rename freely; must not use "Jev" or TypeSafe branding.

## 1. Intent and why

Build a small, fast, open-weights **decision model**: given a question and a set of typed allowed outputs, it returns one typed answer plus a calibrated probability. It never generates free text.

The category was opened by TypeSafe AI's Jev (closed, hosted, launched 2026-09-15). Jev is pure "System 1": one parallel pass, one answer. Its own documented weak spots: counting (error grows with count), answering literal wording instead of meaning, adversarial inputs.

Our novelty comes from how the brain actually decides:

- **Evidence race:** each option has an accumulator; silent internal steps add evidence until one option crosses a threshold (parietal LIP evidence accumulation; Hanks 2014, Zylberberg 2025).
- **Urgency:** a speed/accuracy dial implemented as a collapsing threshold (Thura 2016, Smith 2022).
- **Conflict monitor:** when top options stay close, keep thinking or escalate (anterior cingulate conflict monitoring; Botvinick 2001/2004, Carter 1998).
- **Second-order confidence:** a separate head reads the model's own internal trajectory and predicts "am I right?" (Fleming 2023).
- **Number sense + working-memory slots:** for counting (Nieder 2025, Viswanathan 2013).

Headline: *"A decision model that decides like a brain: an evidence race, not a one-shot guess."*

### 1.1 Competitive landscape (added 2026-12-06)

- **Jev** (TypeSafe): closed, hosted. On LocalLLaMA/typed-decisions test (400 cases), as reported on the dataset card: accuracy 0.727, soft accuracy 0.580, Brier 0.148, ECE 0.144.
- **Laya** (Convai Innovations, `convaiinnovations/laya`): open, Apache 2.0, 421M parameters, encoder-based (ModernBERT/mmBERT), 100+ languages, 512-token input limit. About 33 ms on a T4 (secondary source). On typed-decisions: 0.766 accuracy, 0.471 soft accuracy **after fine-tuning on that benchmark's train split**. **0.362 zero-shot** (random 0.318, majority class 0.461). Very popular (thousands of likes, 80+ Spaces).
- Consequence: "first open Jev alternative" is taken. **New pitch:** *the open decision model that works zero-shot, reads long inputs, follows definitions not just option names, and knows when it's unsure.*
- Expected trade-off: our 0.6B LLM backbone will likely be **slower per pass than Laya** (projected 2–4×). We compete on zero-shot accuracy, long inputs, hard cases and calibration. The urgency dial narrows the gap on easy inputs.
- Related prior art to cite: "Verdict: Encode Once, Decide Many" (arXiv 2610.20778; encode once, answer many questions); "Type-Safe Is Not Error-Free" (arXiv 2609.26758; typed models follow the option *name*, not its definition); TypedBench (arXiv 2610.11392); XDecideBench (arXiv 2611.01370); independent Laya reproduction (arXiv 2609.33843).

**Why the user wants it:** recognition in the AI community. Success = open release that people use, share and cite, with a clear benchmark story against Jev's weak spots.

## 2. Goals, non-goals, anti-goals

Goals
- Typed decisions with calibrated probabilities for arbitrary natural-language questions.
- Adaptive compute: easy inputs finish in 1 step; hard inputs take more, up to a cap.
- `urgency` dial at inference trades latency for accuracy with one model.
- Clear wins over a same-size single-pass baseline on: counting, paraphrase consistency, adversarial NLI, calibration.
- Open weights (Hugging Face), ONNX export, TypeScript SDK, browser demo, short technical report.

Non-goals (v0.1)
- Free-text generation, chat, explanations, code.
- Pretraining from scratch.
- Hosted paid API.
- Multimodal input.
- Learning from user feedback at inference (noradrenaline-style adaptive gain): v2.
- Post-decision "change of mind" steps and fast/slow arbitrator: v2.

Anti-goals (failure even if it "works")
- Easy inputs slower than the single-pass baseline.
- Worse calibration (ECE) than the baseline.
- Performance claims without a reproducible eval script.
- Anything that imitates Jev/TypeSafe naming, branding or API identity.

## 3. Constraints

- Hardware: single Apple M4 Max, 40-core GPU, 48 GB unified memory, ~77 GB free disk.
- Framework: PyTorch with MPS backend; Hugging Face `transformers` + `peft`.
- Backbone license must allow open release: Qwen3-0.6B (Apache 2.0). Scale-up candidate: Qwen3-1.7B.
- Every dataset used must have a license allowing training and redistribution of derived weights; record licenses in `data/LICENSES.md`.
- Python 3.13 available; use a project virtualenv (pin a Python version PyTorch MPS supports, e.g. 3.12, via `uv`).

## 4. Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | Encoder (ModernBERT 150–400M) + race head | Fastest to train/run, but weak world knowledge; loses "answer any question" generality | Rejected |
| **B** | **Small LLM backbone (Qwen3-0.6B, LoRA) + race head, no generation** | Jev-like generality from pretrained knowledge; fits 48 GB; ~1 day/run | **Picked by user** |
| C | Tiny model from scratch | No knowledge, months of compute, no recognition | Rejected |

## 5. Architecture

```
prompt (question + typed options)
   │
   ▼
Qwen3-0.6B + LoRA  ── runs ONCE ──▶ context hidden states H  (seq × 1024)
   │                                   │
   │  option vectors o_i (pooled over each option's tokens)
   ▼                                   ▼
┌──────────── Evidence Cell (loop t = 1..T_max) ────────────┐
│ state tokens: [option slots o_i] + [M memory slots] + [q] │
│ 2 small transformer layers: self-attn over state tokens,  │
│ cross-attn into H (weights shared across steps)           │
│ outputs evidence increment e_i(t) per option              │
│ A_i(t) = A_i(t-1) + e_i(t)                                │
│ stop if margin(A(t)) ≥ B(t)   (B(t) collapses w/ urgency) │
└───────────────────────────────────────────────────────────┘
   │
   ▼
answer = argmax A  ·  p = softmax(A)  ·  confidence head → P(correct)
conflict flag → "escalate" if still unresolved at T_max
```

### 5.1 Input format
- Template (builder finalises): system line, question, numbered options, each option wrapped in marker tokens so its span can be pooled.
- Output types in v0.1:
  - `boolean`: two options (typed-decisions calls this `noul`).
  - `choice`: 2–32 options.
  - `score`: ordered levels 0..K−1 (K ≤ 32), each with a definition. Treated as an ordered choice; the expected level is also reported.
  - `integer`: 0–1000, handled by the number head (5.5), not as listed options.
- Options carry an optional **definition** (typed-decisions "criteria"). Each option span covers name + definition, so the model can follow the definition, not only the name.
- **Multi-question:** one prompt holds one state plus K questions. The backbone runs once per state, and each question runs its own evidence race inside the shared Evidence Cell (option slots tagged with their question id). Single-question datasets are the K = 1 case.
- **Soft labels:** when gold is a probability distribution (typed-decisions), train against it with soft cross-entropy.
- Context window: train at 2,048 tokens; backbone supports more.

### 5.2 Backbone
- Qwen3-0.6B, LoRA (rank 16, attention + MLP projections) to start. Backbone runs once per request; its cost is fixed.
- Option vector o_i = mean of final hidden states over option i's span. The backbone is causal, so earlier options can't see later ones; the Evidence Cell's self-attention over option slots fixes that (assistant's call).
- Throughput budget (assistant's call): cap a training run at ~300k examples × ≤512 tokens average so one run fits in about a day on MPS. Measure tokens/s at M0 and adjust.

### 5.3 Evidence Cell (the core novelty)
- Small transformer block, hidden size 1024 (matches backbone), 2 layers, weights shared across steps; ~10–20M params.
- Per step: self-attention over state tokens, cross-attention into H, then a scalar evidence head per option slot.
- `T_max` = 8 at training. Inference cap configurable.
- Training: unroll all T_max steps; **deep supervision** = cross-entropy on softmax(A(t)) at every step, weights rising with t (early steps still pushed to be right on easy cases). Add a small penalty on |e_i(t)| after the answer is already confidently correct, to encourage early commitment.
- Inference: stop at the first t where margin(A(t)) = A_top1 − A_top2 ≥ B(t).

### 5.4 Urgency (speed/accuracy dial)
- Threshold schedule B(t) = B0 · (1 − u)^t, where u ∈ [0, 1) is the urgency.
- API presets map to u: `careful` = 0.0, `balanced` = 0.15, `fast` = 0.4. B0 is calibrated on validation so `balanced` matches the single-pass baseline's latency on the easy split.
- Needs no extra training: one trained model, many operating points. Report the accuracy-vs-latency curve across u.

### 5.5 Number head and memory slots (counting)
- M = 8 memory slot tokens live in the Evidence Cell state, giving the loop scratch space for tracking/counting.
- Number head: a bank of numerosity-tuned units with log-Gaussian tuning over 0–1000. The answer is decoded as the argmax over integers, and the distribution gives the probability.
- Loss (assistant's call): cross-entropy against a soft target, a Gaussian in log(n+1) space centred on the true count.
- Treat this as the riskiest component. Fallback if exact counting doesn't improve: numbers as `choice` over candidate integers, and report honestly.

### 5.6 Conflict monitor
- conflict(t) = 1 − margin(t) normalised, plus entropy of softmax(A(t)).
- High conflict extends steps (already implied by the threshold). If still unresolved at the inference cap → return `escalate: true` with the best guess.
- v0.1 is rule-based with a threshold tuned on validation. A learned version is v2.

### 5.7 Second-order confidence head
- Small MLP over trajectory features: A(t) series, margins, steps used, final conflict, entropy, backbone pooled vector (detached).
- Trained after the main model, on a **held-out calibration split**, with a binary cross-entropy target of whether the answer was correct.
- Reported probability = this head's output. Measure ECE and Brier score.

## 6. Training data

Reformat each dataset into (question, typed options, answer). Candidate sources; licenses to verify before use:

- Yes/no: BoolQ.
- Inference, including adversarial: MNLI, ANLI rounds 1–3.
- Paraphrase / literal-wording robustness: PAWS, QQP.
- Multiple choice reasoning: ARC, CommonsenseQA, HellaSwag, PIQA.
- Sentiment / intent / moderation: SST-2, Amazon polarity, CLINC150, civil_comments.
- **Synthetic counting** (generated by our script): count items, words, mentions, list entries; counts 0–1000, log-uniform.
- **Synthetic paraphrase consistency**: the same question in 3–5 wordings must give the same answer. Add a consistency loss (KL between paraphrase pairs' final distributions).

Mixing ratios are left to the builder; start equal-weighted by task family.

## 7. Evaluation

**Primary shared scoreboard: `LocalLLaMA/typed-decisions`** (Apache 2.0; 1,200 train / 400 test states, 5 typed questions each, soft teacher labels). Two tracks, always reported separately:
- **Zero-shot:** typed-decisions train is never seen.
- **Fine-tuned:** continue training on typed-decisions train only. Same protocol as Laya's 0.766.
Caveat to state in the report: gold labels come from a teacher model, so scores measure agreement with that teacher.

Baselines
1. Same backbone + LoRA + single-pass linear head (the "System 1" ablation, Jev-like).
2. Zero-shot Qwen3-1.7B scoring options by log-probability.
3. **Laya** (`convaiinnovations/laya`), run locally on the same Mac, same harness, both tracks where possible.
4. Jev: card-reported numbers only (accuracy 0.727, soft accuracy 0.580, Brier 0.148, ECE 0.144), unless API access is granted.

Extra test sets
- **Long-input set:** typed-decisions-style states padded with realistic noise (long traces/logs) to 1k–4k tokens. Shows Laya's 512-token limit honestly, counting how often its input gets truncated.
- **Definition-binding set:** swap which definition is bound to which option name, after arXiv 2609.26758. Measure how often predictions follow the definition.

Speed and token consumption (same Mac, batch 1, warm, median of 100 runs)
- ms per state (all questions answered), for ours at each urgency preset and for Laya.
- Input tokens per state under each model's tokenizer. Neither model generates tokens, so this is the full token cost.
- Reference point: tokens an LLM would spend answering the same 5 questions with chain-of-thought (Qwen3-1.7B, measured on 50 states).

Metrics
- Accuracy per task family.
- ECE and Brier score.
- Mean steps and wall-clock latency on the M4 Max; the accuracy-vs-latency curve across urgency.
- Counting accuracy vs true count (headline chart).
- Paraphrase consistency rate.
- ANLI R3 accuracy.
- Escalate precision: of flagged items, how many were actually wrong.

Ablations: no loop (T = 1), no memory slots, no confidence head (raw softmax), no consistency loss, no urgency.

All numbers produced by one script, `eval/run_all.py`, with fixed seeds; results written to `results/` as JSON plus a Markdown table.

## 8. Deliverables

1. `er/` Python package: model, training, inference.
2. Weights on the Hugging Face Hub (user account `arkapravasinha`), Apache 2.0, with model card.
3. ONNX export (int8 quantised variant) runnable via transformers.js.
4. TypeScript SDK: typed questions defined in code, with `urgency` option; returns `{answer, probability, steps, escalate}`.
5. Browser demo (HF Space): live answer, confidence bar, step counter that visibly "thinks longer" on hard questions.
6. Technical report (arXiv-style) with all charts.

## 9. Milestones

- M0: environment, data pipeline, single-pass baseline trained and evaluated.
- M1: Evidence Cell + deep supervision; beats baseline at equal or lower mean latency.
- M2: urgency curve, conflict/escalate, confidence head; calibration report.
- M3: number head + memory slots; counting chart.
- M4: ONNX export, TypeScript SDK, browser demo.
- M5: report, model card, release.

Go/no-go after M1: if the evidence race does not beat the single-pass baseline on at least two of the target metrics, stop and rethink before M2.

## 10. Project layout

```
model/
  er/            # package: data/, model/, train/, infer/
  eval/          # run_all.py and per-benchmark scripts
  data/          # download + build scripts, LICENSES.md (raw data git-ignored)
  sdk-ts/        # TypeScript SDK
  demo/          # browser demo
  docs/
  results/
```

## 11. Left to the builder

- Exact prompt template and option marker tokens.
- LoRA rank, learning rates, batch size, deep-supervision weights, penalty coefficient.
- Dataset mixing ratios and train/val/calibration split sizes.
- Choosing B0 and the urgency presets from validation curves.
- Disk management: cache datasets compactly; delete raw downloads after processing.

## 12. Calls made by the assistant (user to check)

- Working name "EvidenceRace" / `er-0.6b`.
- Apache 2.0 license for released weights and code.
- PyTorch + MPS, ONNX + transformers.js for browser and TS SDK.
- Evidence Cell as a small separate looped block, rather than re-running the backbone's top layers. Cheaper per step; the backbone runs once.
- Deep supervision instead of PonderNet-style learned halting. Simpler and stable; halting comes from the threshold.
- v0.1 output types: boolean, choice, score, integer. Multi-label later.
- Multi-question encoding (one backbone pass per state) added to match typed-decisions; credited to prior art, not claimed as novelty.
- Primary scoreboard: typed-decisions, zero-shot and fine-tuned tracks reported separately; Laya as a run-locally baseline.
- Change-of-mind steps, fast/slow arbitration and adaptive gain deferred to v2.
- Go/no-go gate after M1.
