# Chunked evidence reading (EvidenceRace v1.1) — short design

## Intent and why

The loop diagnosis (`results/loop_diagnosis.md`) shows the evidence race never races. Every step cross-attends to the same backbone states, and the option slots start from the answer-list spans, which already see the whole state. So step 1 has all the information: 99.4% of answers are fixed there, and later evidence is 23–70× smaller.

The fix makes each step bring new information, so the core theory ("an evidence race, not a one-shot guess") is actually tested.

## Goals

- Accuracy that rises with step count (the drift-diffusion signature), with the most gain on long inputs.
- Escalation and urgency keep working.

## Non-goals

- A latency win in this version: the backbone still reads the whole input once.
- Definition-swap training.

## Anti-goals

- Leaking the full state into step 1 by any path.

## Approaches

| | Approach | Trade-off |
|---|---|---|
| A | KV-cache reading: run the backbone chunk by chunk and stop early | Real speed win on long inputs, but about 2× the code and harder training (cache plus gradient checkpointing) |
| **B (picked)** | Masked reading: backbone runs once (causal); at step t the cell cross-attends only to the question block plus state chunk t | Cheap, warm-starts from race_v2, tests the theory directly. No speed win |
| C | Cap evidence per step | Spreads the same vote across steps; no new information; does not test the theory |

B is picked because it tests the theory for the least code and time. If B shows accuracy rising with steps, A becomes the speed follow-up.

## Design (B)

1. **Option slots start from the question block.** `encode` also returns, for each option, the token span of its `(k) name[: definition]` line in the question block, plus the token range of the state. Qwen is causal, so these spans have not seen the state. The answer-list spans are no longer used by the race.
2. **Chunks.** Split the state's token range into T = t_max = 8 contiguous, near-equal chunks; for states shorter than 8 tokens, some chunks are empty. Because the backbone is causal, chunk t's hidden states contain only the question block and chunks 1..t.
3. **Per-step cross-attention mask.** At step t the cell sees the question block plus chunk t. The memory and state slots carry what was read in earlier chunks.
4. **Loss.** Unchanged: deep-supervised CE, commit penalty and consistency KL. Deep supervision still weights later steps more, (t+1)/Z.
5. **Inference.** Unchanged race and collapsing bound. Early stop means "decided before reading the rest", which sets up approach A later.
6. **Integer questions.** Unchanged; they still read the answer-list position.
7. **Training.** Warm-start from race_v2 (LoRA plus cell). About 3–4k steps on the same training mix and schedule (`--stable`, warmup, cosine), about 8–10 h.
8. **Evaluation.** Run `loop_diag.py` (accuracy by step), the M1 gate, the ablations (`no_loop` should now hurt), unseen sets and the typed-decisions fine-tune.

## Success test

Accuracy at step 8 is above step 1 by a clear margin, and `no_loop` loses accuracy. If accuracy stays flat, the theory fails honestly for this setting.

## Left to the builder

- Mask implementation details.
- Handling empty chunks (the cell sees only the question block).
- Exact step count for warm-start training.
