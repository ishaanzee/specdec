"""Prompt lookup: the suffix index against a brute-force search, and the policy's bookkeeping.

    .venv/bin/python -m pytest tests/test_lookup.py -q
"""
import numpy as np
import pytest

from mlx_spec.lookup import LookupPolicy, SuffixLookup


def brute(t, k, n_min=3, max_len=32):
    """Longest earlier match of the end of ``t`` (at least n_min tokens), the latest among equals."""
    n = len(t)
    best, blen = -1, 0
    for p in range(n - 1):
        j = 0
        while j < max_len and p - j >= 0 and t[p - j] == t[n - 1 - j]:
            j += 1
        if j >= n_min and j >= blen:
            best, blen = p, j
    if best < 0:
        return [], 0, -1
    return list(t[best + 1: best + 1 + k]), blen, best + 1


@pytest.mark.parametrize("seed", range(6))
def test_find_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    vocab = [5, 40, 2000][seed % 3]                      # few distinct tokens: many candidates and long matches
    t = rng.integers(0, vocab, 400).tolist()
    for a, b, c in [(10, 60, 200), (30, 55, 330)]:        # planted copies
        t[c: c + b - a] = t[a:b]
    lk = SuffixLookup()
    lk.start(t[:50])
    for i in range(50, len(t)):
        lk.extend(t[i: i + 1])
        got, want = lk.find(5), brute(t[: i + 1], 5)
        assert got == (want[0], want[1], want[2]), (i, got, want)


def test_extend_in_pieces_equals_start():
    rng = np.random.default_rng(0)
    t = rng.integers(0, 7, 3000).tolist()
    a, b = SuffixLookup(), SuffixLookup()
    a.start(t)
    b.start(t[:1])
    for i in range(1, len(t), 37):
        b.extend(t[i: i + 37])
    assert a.n == b.n and np.array_equal(a.key[: a.n], b.key[: b.n]) and a.find(5) == b.find(5)


def test_no_match_and_short_context():
    lk = SuffixLookup()
    lk.start([1, 2])
    assert lk.find(5) == ([], 0, -1)
    lk.extend([3, 4, 5, 6])
    assert lk.find(5) == ([], 0, -1)
    lk.extend([1, 2, 3])
    assert lk.find(5) == ([4, 5, 6, 1, 2], 3, 3)


def test_policy_learns_and_follows_a_copy():
    pol = LookupPolicy()
    # proposals that keep failing on the second token: lookup stops being chosen
    for _ in range(12):
        pol.update([7, 8, 9], 5, 100, [7, 1], used=False, n_sent=2, n_acc=1)
    assert pol.depth(5, "short", p1=0.9) == 0
    # proposals that are right: chosen, and deep
    for _ in range(12):
        pol.update([7, 8, 9, 10, 11], 20, 100, [7, 8, 9, 10, 11], used=False, n_sent=2, n_acc=2)
    assert pol.depth(5, "long", p1=0.9) == pol.DEPTH
    # a round whose emitted tokens all matched: the next proposal at the following source index is a streak
    pol.update([7, 8, 9, 10, 11], 20, 100, [7, 8, 9], used=True, n_sent=2, n_acc=2)
    assert pol.kind(20, 103) == "streak" and pol.kind(20, 104) == "long"
    assert pol.depth(5, "streak") >= 4          # at the prior (0.95 per token) the fifth draft does not pay yet
    pol.q["streak"] = [1.0] * pol.DEPTH
    assert pol.depth(5, "streak") == pol.DEPTH
    # a miss ends the streak
    pol.update([7, 8, 9], 20, 103, [7, 3], used=True, n_sent=3, n_acc=1)
    assert pol.expect == -1 and (pol.rounds, pol.sent, pol.accepted) == (2, 5, 3)
