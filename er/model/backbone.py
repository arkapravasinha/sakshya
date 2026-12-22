"""Qwen3 backbone with LoRA, run once per state, plus option-span pooling."""

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoConfig, AutoModel

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class Backbone(nn.Module):
    def __init__(self, name: str = "Qwen/Qwen3-0.6B", lora_rank: int = 16, config_override: dict | None = None,
                 torch_dtype: torch.dtype | None = None, gradient_checkpointing: bool = False):
        super().__init__()
        if config_override:
            cfg = AutoConfig.from_pretrained(name)
            for k, v in config_override.items():
                setattr(cfg, k, v)
            base = AutoModel.from_config(cfg)
        else:
            base = AutoModel.from_pretrained(name, dtype=torch_dtype)
        if gradient_checkpointing:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        lora = LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.05, target_modules=LORA_TARGETS)
        self.model = get_peft_model(base, lora)
        self._d = base.config.hidden_size

    @property
    def d(self) -> int:
        return self._d

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def pool_options(H: torch.Tensor, spans: list[list[tuple[int, int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of H over each option span. Returns (B, N_max, d) vectors and a (B, N_max) real-option mask."""
    B, L, d = H.shape
    n_max = max((len(s) for s in spans), default=0)
    w = torch.zeros(B, n_max, L, dtype=H.dtype, device=H.device)
    mask = torch.zeros(B, n_max, dtype=torch.bool, device=H.device)
    for b, row in enumerate(spans):
        for i, (s, e) in enumerate(row):
            w[b, i, s:e] = 1.0 / (e - s)
            mask[b, i] = True
    return w @ H, mask
