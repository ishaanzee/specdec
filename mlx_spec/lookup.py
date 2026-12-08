"""Prompt-lookup drafts for agent turns: copy what followed the same text earlier.

When a model rewrites a file, fills an edit tool's old / new strings or quotes
code, most of its tokens already stand in the context. ``SuffixLookup`` finds
the longest earlier occurrence of the context's last tokens and proposes what
followed it; ``LookupPolicy`` decides per round whether such a proposal is
worth more than the MTP head's drafts, from acceptance rates it tracks while
generating (every proposal is scored against the tokens that were emitted,
whether it was sent or not, so learning that lookup does not work on a text
costs nothing).

The costs behind the decisions, in units of a one-row pass: ``PASS[T]`` for a
pass of T rows (measured; a row costs more the more there are, so even a copy
that is always right gains little past 5 drafts) and a draft-head step
``HEAD``.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

# pass time by rows, relative to one row (25.6 / 31.0 / 35.3 / 41.7 / 49.3 / 58.1 ms, notes/qwen4.md)
PASS = (0.0, 1.0, 1.21, 1.38, 1.63, 1.93, 2.27)
HEAD = 0.12    # a chained draft-head step, ~4 ms


class SuffixLookup:
    """The longest earlier match of the token sequence's end.

    ``find(k)`` returns ``(continuation, match length, source index)``: up to
    ``k`` tokens that followed the best earlier occurrence of the last tokens,
    how many tokens matched (``n_min`` .. ``max_len``; longer wins, then the
    more recent) and where the continuation starts. Candidates are the earlier
    positions with the same last ``n_min`` tokens, found with one vector
    compare over the context (~40 us at 64k tokens).
    """

    def __init__(self, n_min: int = 3, max_len: int = 32, max_cand: int = 64):
        assert 1 <= n_min <= 3
        self.n_min, self.max_len, self.max_cand = n_min, max_len, max_cand
        self.t = np.zeros(1024, np.int64)
        self.key = np.zeros(1024, np.int64)     # key[i]: the n_min tokens that end at i, packed
        self.n = 0

    def start(self, tokens) -> None:
        self.n = 0
        self.extend(tokens)

    def extend(self, tokens) -> None:
        m = len(tokens)
        if not m:
            return
        if self.n + m > self.t.size:
            cap = max(2 * self.t.size, self.n + m)
            self.t, self.key = np.resize(self.t, cap), np.resize(self.key, cap)
        lo, hi = self.n, self.n + m
        self.t[lo:hi] = tokens
        # token ids are below 2^21: n_min of them fit one int64
        k = self.t[lo:hi].copy()
        for j in range(1, self.n_min):
            prev = np.full(m, -1, np.int64)       # positions before the start never match
            a = max(lo - j, 0)
            prev[min(a - (lo - j), m):] = self.t[a: max(hi - j, a)]
            k = np.where(prev >= 0, k | (prev << (21 * j)), -1 - np.arange(lo, hi))
        self.key[lo:hi] = k
        self.n = hi

    def find(self, k: int) -> Tuple[List[int], int, int]:
        n, t = self.n, self.t
        if k <= 0 or n <= self.n_min:
            return [], 0, -1
        cand = np.flatnonzero(self.key[: n - 1] == self.key[n - 1])
        if not cand.size:
            return [], 0, -1
        cand = cand[-self.max_cand:]
        best = int(cand[-1])
        length = self.n_min
        if cand.size > 1:
            # extend every candidate's match backwards; the longest wins, then the latest
            alive = np.ones(cand.size, bool)
            mlen = np.full(cand.size, self.n_min)
            for j in range(self.n_min, self.max_len):
                ok = cand - j >= 0
                ok[ok] = t[cand[ok] - j] == t[n - 1 - j] if n - 1 - j >= 0 else False
                alive &= ok
                if not alive.any():
                    break
                mlen[alive] = j + 1
            top = mlen.max()
            best, length = int(cand[np.flatnonzero(mlen == top)[-1]]), int(top)
        else:
            j = self.n_min
            while j < self.max_len and best - j >= 0 and t[best - j] == t[n - 1 - j]:
                j += 1
            length = j
        cont = t[best + 1: min(best + 1 + k, n)].tolist()
        return cont, length, best + 1


class LookupPolicy:
    """When to send lookup drafts, and how many.

    Acceptance of the i-th lookup token given the earlier ones, tracked per
    kind of match: ``short`` (under ``LONG`` matched tokens), ``long``, and
    ``streak`` (the previous proposal was right in everything that could be
    checked and this one continues at the same source: the model is copying).
    """

    LONG = 12
    DEPTH = 5      # drafts: a 6-row pass, the most the kernels take (q4_fast.MAX_T)
    MARGIN = 1.08

    def __init__(self):
        # short matches start below what pays: they have to earn it in the scoring first
        self.q = {"short": [0.4] * self.DEPTH, "long": [0.7] * self.DEPTH, "streak": [0.95] * self.DEPTH}
        self.a2 = 0.6          # second MTP draft: sent and accepted, given the first was accepted
        self.expect = -1       # source index a continuing copy would have this round
        self.rounds = self.sent = self.accepted = 0

    def kind(self, mlen: int, src: int) -> str:
        return "streak" if src == self.expect and src >= 0 else "long" if mlen >= self.LONG else "short"

    def depth(self, n_cont: int, kind: str, p1: Optional[float] = None) -> int:
        """How many lookup tokens to send (0: use the MTP drafts). ``p1``: the
        head's confidence in its first draft when that draft equals the first
        lookup token; None when the head was not asked."""
        q = list(self.q[kind])
        if p1 is not None:
            q[0] = max(q[0], p1)
        first = q[0]
        # two MTP drafts: the head's second step, and its first when it has not been asked yet.
        # MARGIN: the estimates are rough, and near break-even a wrong copy costs rows
        best_j, best_v = 0, self.MARGIN * (1.0 + first + first * self.a2) / (PASS[3] + HEAD * (2 if p1 is None else 1))
        e, p = 1.0, 1.0
        for j in range(1, min(n_cont, self.DEPTH) + 1):
            p *= q[j - 1]
            e += p
            v = e / PASS[j + 1]
            if v > best_v:
                best_j, best_v = j, v
        return best_j if best_j >= 2 else 0

    def update(self, cont: List[int], mlen: int, src: int, new: List[int], used: bool, n_sent: int, n_acc: int) -> None:
        """After a round. ``cont`` / ``mlen`` / ``src``: the round's proposal (may be
        empty); ``new``: the tokens the round emitted (accepted drafts, then the
        model's own next token); ``used``: the proposal was sent."""
        if used:
            self.rounds += 1
            self.sent += n_sent
            self.accepted += n_acc
        elif n_sent:
            # MTP round: how the second draft fared, for the comparison in depth()
            if n_acc >= 1:
                self.a2 = 0.9 * self.a2 + 0.1 * (1.0 if n_acc >= 2 else 0.0)
        if not cont:
            self.expect = -1
            return
        q = self.q[self.kind(mlen, src)]
        m = 0
        for i in range(min(len(cont), len(new), self.DEPTH)):
            hit = cont[i] == new[i]
            q[i] = 0.8 * q[i] + 0.2 * (1.0 if hit else 0.0)
            if not hit:
                break
            m += 1
        # a copy goes on if everything that could be compared matched
        self.expect = src + len(new) if m == min(len(cont), len(new)) and m == len(new) else -1
