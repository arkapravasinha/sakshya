# Training throughput (Task 7)

- Device: Apple M4 Max (MPS), bf16 autocast, Qwen3-0.6B + LoRA r16, baseline head.
- Bench: batch 8 × 512 tokens, forward + backward + AdamW: **2,495 tokens/s** (measured while a data build ran in parallel).
- Train mix: 300,000 examples, mean 189 tokens/example (2,000-example sample).
- Estimate: ~6.3 h per epoch before padding overhead. Under the 24 h budget, so `train_cap` stays 300,000.
