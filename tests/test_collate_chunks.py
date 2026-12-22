from er.train.collate import collate
from tests.conftest import bq


def test_collate_carries_chunk_fields(tok):
    exs = [bq("short", ["a", "b"], 0), bq("a much longer state with many more words in it", ["x", "y", "z"], 1)]
    b = collate(exs, tok)
    assert [len(r) for r in b.prefix_option_spans] == [2, 3]
    assert len(b.state_range) == 2 and len(b.prefix_len) == 2
    for (s, e), p in zip(b.state_range, b.prefix_len):
        assert p <= s <= e
