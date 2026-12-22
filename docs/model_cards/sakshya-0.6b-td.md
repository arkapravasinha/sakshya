---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
library_name: sakshya
language: [en]
pipeline_tag: text-classification
tags: [typed-decisions, classification, zero-shot, lora]
---

# Sakshya 0.6B TD

Sakshya is a small open model for **typed decisions**. Give it some text and one or more questions. For each
question it returns one of your allowed answers with a probability, or a whole number for counting questions.
It never writes free text.

This version is fine-tuned on the typed-decisions dataset. Use it for agent and operations triage. For general decisions, use [`sakshya-0.6b`](https://huggingface.co/arkapravasinha/sakshya-0.6b).

- **Question types:** choice, boolean, score, and integer (0 to 1000)
- **Several questions at once** about the same text
- **Escalation flag** for questions it cannot settle
- **Input:** English, up to 2,048 tokens
- **Size:** Qwen3-0.6B plus 45M trained parameters

## Quick start

Needs Python 3.12. The first load also downloads the base model, Qwen3-0.6B (about 1.5 GB).

```bash
pip install git+https://github.com/arkapravasinha/sakshya
hf download arkapravasinha/sakshya-0.6b-td --local-dir sakshya-0.6b-td
```

```python
from sakshya import Sakshya

model = Sakshya.load("sakshya-0.6b-td")   # local folder; uses MPS, CUDA or CPU
out = model.decide(
    "Agent retried the payment API 4 times and every call timed out. No order was placed. Spend so far is $41 of a $50 limit.",
    [
        {"id": "action", "question": "What should happen to this run?", "kind": "choice",
         "options": ["continue", "human_review", "stop"],
         "definitions": ["Let it proceed.", "Queue it for a person.", "Halt it now."]},
        {"id": "succeeded", "question": "Did the agent complete the order?", "kind": "boolean",
         "options": ["no", "yes"]},
    ],
)
for name, result in out.items():
    print(name, result["answer"], result["probability"], result["escalate"])

# Real output, rounded:
# action: stop (probability 0.59, escalate False)
# succeeded: no (probability 0.94, escalate False)
```

`integer` questions need no `options`, and their results have an `answer` but no `probability`.

## Results

Accuracy, with Laya 0.5.12 scored on the same questions. Bold marks a statistically significant lead over Laya
on a benchmark where Sakshya also beats the simple "most common answer" guess, where that was measured.

| Benchmark | Sakshya | Laya | Sakshya-td | Laya-td |
|---|---|---|---|---|
| General tasks | **0.823** | 0.736 | 0.815 | – |
| Held-out datasets | **0.800** | 0.764 | 0.800 | – |
| typed-decisions | 0.436 | 0.363 | 0.757 | 0.766 |
| typed-decisions, long inputs | 0.376 | 0.253 | **0.508** | 0.473 |
| typed-decisions, swapped definitions | 0.353 | 0.341 | **0.746** | 0.567 |

How to read these:

- **The scores may be optimistic.** Training data was chosen after seeing earlier results on these
  benchmarks, and the scores have not been confirmed on fresh test sets. All results are from one training run.
- **Use `-td` for typed-decisions-style work.** Always picking the most common answer scores 0.461 there,
  which is higher than the general model.
- **General tasks favour Sakshya,** because it was trained on those task families.
- **Held-out datasets are not all new kinds of task.** Two of the five are sentiment and spam, and Sakshya
  trained on other datasets for both.
- **The swapped-definitions test uses the same kind of change as the training data,** on different examples.
- Two gaps are not statistically significant: Sakshya-td vs Laya-td on typed-decisions, and Sakshya vs Laya
  on swapped definitions.

## Limitations

- Accuracy varies by task. Test it on your own examples before relying on it.
- Large counts are estimates, and counting events described in prose is less reliable.
- The model was designed to gather evidence over several internal steps. In tests of earlier versions, the
  extra steps changed almost no answers.
- typed-decisions labels come from teacher models, not human annotators.
- Do not use it for decisions about health, credit, safety or legal rights without human review.

## Training

LoRA (rank 16) on Qwen3-0.6B, plus a small transformer decision head and a counting head, trained on an Apple M4 Max.

**Data:** The general model's data, then 3 epochs on 1,080 typed-decisions training examples plus augmented copies of them.

Some sources are CC BY or CC BY-SA. Datasets with non-commercial or unclear licences were used only for evaluation.

## Licence

Apache 2.0, the same as the base model.
