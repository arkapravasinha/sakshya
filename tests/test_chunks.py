import torch

from er.model.chunks import chunk_masks


def _am(B, L):
    return torch.ones(B, L, dtype=torch.long)


def test_chunks_partition_state():
    m = chunk_masks(_am(1, 40), [10], [(12, 32)], 4)
    state = torch.zeros(40, dtype=torch.bool)
    state[12:32] = True
    chunk_only = m[:, 0] & ~torch.arange(40).lt(10)
    assert (chunk_only.sum(0) <= 1).all()                  # disjoint
    assert torch.equal(chunk_only.any(0), state)           # union = state
    assert [int(c.sum()) for c in chunk_only] == [5, 5, 5, 5]
    assert chunk_only[0, 12:17].all() and chunk_only[3, 27:32].all()


def test_prefix_visible_every_step():
    m = chunk_masks(_am(1, 40), [10], [(12, 32)], 4)
    assert m[:, 0, :10].all()


def test_nothing_after_state_visible():
    m = chunk_masks(_am(1, 40), [10], [(12, 32)], 4)
    assert not m[:, 0, 32:].any() and not m[:, 0, 10:12].any()


def test_short_state_empty_chunks_keep_prefix():
    m = chunk_masks(_am(1, 20), [5], [(7, 10)], 8)
    assert m[:, 0, :5].all()
    assert int(m[:, 0, 5:].sum()) == 3
    assert all(int(m[t, 0].sum()) >= 5 for t in range(8))


def test_rows_with_different_prefix_len():
    am = _am(2, 30)
    am[1, 25:] = 0
    m = chunk_masks(am, [4, 8], [(6, 14), (10, 20)], 2)
    assert m[:, 0, :4].all() and not m[:, 0, 4:6].any()
    assert m[:, 1, :8].all() and not m[:, 1, 8:10].any()
    assert m[0, 1, 10:15].all() and m[1, 1, 15:20].all()


def test_padding_never_visible():
    am = _am(1, 20)
    am[0, 15:] = 0
    m = chunk_masks(am, [5], [(6, 20)], 2)
    assert not m[:, 0, 15:].any()
