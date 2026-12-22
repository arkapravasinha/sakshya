# Sakshya

A small open model for **typed decisions**. Give it some text and one or more questions. For each question it
returns one of your allowed answers with a probability, or a whole number for counting questions. It flags the ones
it cannot settle and never writes free text.

*Sakshya* (साक्ष्य) is Sanskrit for "evidence". It is built on Qwen3-0.6B and runs on a laptop.

| Model | Use it for |
|---|---|
| [`sakshya-0.6b`](https://huggingface.co/arkapravasinha/sakshya-0.6b) | General decisions on tasks you define |
| [`sakshya-0.6b-td`](https://huggingface.co/arkapravasinha/sakshya-0.6b-td) | Agent and operations triage (fine-tuned on typed-decisions) |

## Quick start

Needs Python 3.12. The first load also downloads the base model, Qwen3-0.6B (about 1.5 GB).

```bash
pip install git+https://github.com/arkapravasinha/sakshya
hf download arkapravasinha/sakshya-0.6b --local-dir sakshya-0.6b
```

```python
from sakshya import Sakshya

model = Sakshya.load("sakshya-0.6b")   # local folder; uses MPS, CUDA or CPU
out = model.decide(
    "I can't log in. It says my password is wrong and the reset email never arrives.",
    [
        {"id": "topic", "question": "What is this ticket about?", "kind": "choice",
         "options": ["account_access", "billing", "shipping", "other"]},
        {"id": "locked_out", "question": "Is the user locked out?", "kind": "boolean",
         "options": ["no", "yes"]},
    ],
)
for name, result in out.items():
    print(name, result["answer"], result["probability"], result["escalate"])

# Real output, rounded:
# topic: account_access (probability 0.55, escalate False)
# locked_out: yes (probability 0.99, escalate False)
```

| Question kind | Answer |
|---|---|
| `choice` | One of your options |
| `boolean` | One of exactly two options |
| `score` | One of your ordered options |
| `integer` | A whole number from 0 to 1000 (no `options` needed, no `probability` returned) |

- Add `definitions`, one per option, to say what each option means.
- Set `urgency` to `careful`, `balanced` or `fast` to change how readily the model escalates.

## Results

Accuracy, with [Laya](https://huggingface.co/convaiinnovations/laya) 0.5.12 scored on the same questions. Bold
marks a statistically significant lead over Laya on a benchmark where Sakshya also beats the simple "most common
answer" guess, where that was measured.

| Benchmark | Sakshya | Laya | Sakshya-td | Laya-td |
|---|---|---|---|---|
| General tasks | **0.823** | 0.736 | 0.815 | – |
| Held-out datasets | **0.800** | 0.764 | 0.800 | – |
| typed-decisions | 0.436 | 0.363 | 0.757 | 0.766 |
| typed-decisions, long inputs | 0.376 | 0.253 | **0.508** | 0.473 |
| typed-decisions, swapped definitions | 0.353 | 0.341 | **0.746** | 0.567 |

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

Details, significance tests and earlier versions are in [`results/`](results/README.md).

## What did and did not work

- **Worked: targeted training data.** Adding examples with swapped definitions took that test from 0.235 to
  0.730 on the fine-tuned model.
- **Did not work: the original idea.** The model was designed to gather evidence over several internal steps
  before answering. The extra steps changed almost no answers. See the
  [research audit](results/research_audit.md) and [loop diagnosis](results/loop_diagnosis.md).

## Development

Uses [uv](https://docs.astral.sh/uv/). Developed on an Apple M4 Max with 48 GB of memory.

```bash
uv sync
uv run pytest
```

[`scripts/README.md`](scripts/README.md) lists the training steps in order.

| Path | What it holds |
|---|---|
| `sakshya/` | Public API and release export |
| `er/` | Model, data pipeline, training and inference |
| `eval/` | Evaluation, speed benchmark and Laya runner |
| `scripts/` | Data builds, training pipelines and diagnostics |
| `results/` | Score tables and research notes, including negative results |
| `docs/` | Model cards and design documents |
| `tests/` | Unit tests |

## Licence

Code and weights are Apache 2.0. Training data licences are listed in [`data/LICENSES.md`](data/LICENSES.md).
