"""Per-step reading masks for the chunked evidence race: step t sees the question block plus state chunk t."""

import torch


def chunk_masks(attention_mask: torch.Tensor, prefix_len: list[int], state_range: list[tuple[int, int]],
                T: int) -> torch.Tensor:
    """(T, B, L) bool, True = visible at step t: every question-block token, plus the tokens of the t-th of T
    near-equal contiguous chunks of the row's state. Padding is never visible."""
    B, L = attention_mask.shape
    m = torch.zeros(T, B, L, dtype=torch.bool, device=attention_mask.device)
    for b in range(B):
        m[:, b, : prefix_len[b]] = True
        s, e = state_range[b]
        for t, idx in enumerate(torch.arange(s, e).tensor_split(T)):
            if len(idx):
                m[t, b, int(idx[0]): int(idx[-1]) + 1] = True
    return m & attention_mask.bool().unsqueeze(0)
