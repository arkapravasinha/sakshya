import pytest
import torch

from er.model.backbone import Backbone, pool_options
from tests.conftest import TINY



@pytest.fixture(scope="module")
def tiny_backbone():
    torch.manual_seed(0)
    return Backbone(config_override=TINY)


def test_pool_matches_manual_mean():
    H = torch.randn(1, 10, 4)
    O, m = pool_options(H, [[(2, 4), (5, 9)]])
    assert torch.allclose(O[0, 1], H[0, 5:9].mean(0)) and m.tolist() == [[True, True]]


def test_pool_pads_mixed_option_counts():
    O, m = pool_options(torch.randn(2, 10, 4), [[(0, 2), (2, 4), (4, 6)], [(0, 3), (3, 5)]])
    assert O.shape == (2, 3, 4) and m.tolist() == [[True, True, True], [True, True, False]]
    assert torch.all(O[1, 2] == 0)


def test_pool_handles_no_options():
    O, m = pool_options(torch.randn(2, 10, 4), [[], []])
    assert O.shape == (2, 0, 4) and m.shape == (2, 0)


def test_forward_shape(tiny_backbone):
    ids = torch.randint(0, 1000, (2, 7))
    H = tiny_backbone(ids, torch.ones_like(ids))
    assert H.shape == (2, 7, 64) and tiny_backbone.d == 64


def test_only_lora_params_trainable(tiny_backbone):
    names = [n for n, p in tiny_backbone.named_parameters() if p.requires_grad]
    assert names and all("lora" in n for n in names)
