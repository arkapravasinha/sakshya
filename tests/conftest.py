import pytest
import torch
from transformers import AutoTokenizer

from er.data.schema import DecisionExample, Question

BACKBONE = "Qwen/Qwen3-0.6B"
TINY = dict(hidden_size=64, num_hidden_layers=2, intermediate_size=128, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16)


@pytest.fixture(scope="session")
def tok():
    return AutoTokenizer.from_pretrained(BACKBONE)


def make_tiny_backbone():
    from er.model.backbone import Backbone
    torch.manual_seed(0)
    return Backbone(config_override=TINY)


@pytest.fixture
def tiny_backbone():
    return make_tiny_backbone()


def bq(state, options, answer, qid="q", kind="choice", soft=None, group_id=None):
    return DecisionExample(state, [Question(qid, "Which?", kind, list(options), None, answer, soft)], "t",
                           group_id=group_id)


@pytest.fixture
def mixed_examples():
    return [bq("first state", ["a", "b", "c"], 2), bq("second", ["yes", "no"], 0, kind="boolean")]


@pytest.fixture
def tiny_batch_mixed(tok, mixed_examples):
    from er.train.collate import collate
    return collate(mixed_examples, tok)


@pytest.fixture
def eight_examples():
    words = ["red", "blue", "green", "gold", "pink", "gray", "teal", "navy"]
    return [bq(f"The colour is {w}.", ["warm", "cool"], i % 2, kind="boolean") for i, w in enumerate(words)]
