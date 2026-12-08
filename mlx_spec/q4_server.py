"""OpenAI- and Ollama-compatible HTTP server for Qwen4-35B-A3B.

    scripts/gpu.py .venv/bin/python -m mlx_spec serve-q4          # port 8082

The HTTP layer, streaming text / tool-call parsing and sampling are
``server.py``'s (written for the 27B); this file adds

* ``Q4Engine``: the Qwen4 model on the hand-written kernels (``q4_fast``),
  MTP drafts with the confidence gate, and a prompt cache across requests.
  The attention KV caches can be trimmed to any length, the 30 gated-delta
  states (and the n-gram layer's window) cannot, so the engine snapshots them
  (~65 MB each) before the prompt's last ``<|im_start|>``, at the end of the
  prompt and at the end of the generation, and a new request continues from
  the longest snapshot that is a prefix of its prompt. A coding agent's long
  system prompt + tools is read once, then every turn only reads what is new.
* Ollama's API on the same port (``/api/chat``, ``/api/generate``,
  ``/api/tags``, ``/api/show``, ``/api/version``, ``/api/ps``), so
  ``OLLAMA_HOST=127.0.0.1:8082 ollama run qwen4`` and Ollama clients work.

Thinking is off unless the request asks for it (``reasoning_effort``,
``chat_template_kwargs.enable_thinking``, Ollama's ``think``) or ``--think``.
"""

import argparse
import datetime
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import mlx.core as mx

from . import q4_fast, qwen4
from .lookup import LookupPolicy, SuffixLookup
from . import server as S

DEFAULT_MODEL = str(Path(__file__).resolve().parent.parent / "models/qwen4-unc-oq4e")
DEFAULT_TOK = str(Path(__file__).resolve().parent.parent / "models/qwen4-tok")
# Tokens per prefill pass. 1024 reads 5% faster than 512 (542 against 517 tok/s on a 28k
# prompt: with twice the rows per expert the sorted expert gather runs at 3.9 instead of
# 2.9 TFLOPS) for 0.8 GB more memory while reading; 2048 is no faster.
PREFILL_STEP = 1024
# MLX keeps freed buffers (and keeps them wired). A long prefill leaves GBs of
# them on top of the 22 GB of weights and the machine starts swapping: requests
# then stall for ~40 s. Decoding only reuses small buffers.
CACHE_LIMIT = 1 << 30
MIN_REUSE = 32  # tokens a cached prefix must have to be reused
# A system prompt of at least this many tokens is also kept apart from the conversations
# (``_Prefix``): opencode sends the same 11k tokens of tools and instructions at the start of
# every session, and a conversation slot that held them is gone as soon as two other
# conversations have come by.
MIN_PREFIX = 2048
SNAP_GAP = 256   # no extra snapshot closer than this to one that exists


@dataclass
class Snapshot:
    pos: int            # tokens consumed by the target cache
    lin: list           # per Q4Cache: its slots (conv window, state[, PLE window, n-gram history])
    logits: mx.array    # [V] logits after tokens[:pos]
    h_last: mx.array    # [hc * d] hidden of token pos - 1 (the MTP head's next pair starts with it)
    sticky: bool = False  # the end of the system prompt: kept when the list is trimmed


@dataclass
class _Prefix:
    """A system prompt (everything in front of the first user turn) that new
    conversations start from: its tokens, copies of the attention caches' rows for
    them and of the MTP head's, and the snapshots inside it. Snapshots sit at its
    end, at the starts of its messages, and where it stopped matching a prompt
    kept before it (two sessions in different folders share opencode's prompt up
    to the line with the folder name; a third one restarts there).

    The rows and the snapshots come from one read: a restart from a snapshot then
    continues bit for bit like that read. (A snapshot from another read of the
    same tokens would also be a valid state, but its arithmetic differs in the
    last bits wherever the chunks were cut differently.)"""
    tokens: List[int]
    att: list            # per attention cache: (keys, values, indexer keys, indexer values), rows [:len(tokens)]
    head: tuple          # the MTP head's cache, rows [:len(tokens) - 1]
    snaps: List[Snapshot]
    used: float = 0.0
    file: Optional[str] = None   # where it is saved (the store survives restarts)
    dirty: bool = True           # not saved yet, or changed since


PREFIX_FORMAT = "1"   # of the files below; change it when a snapshot's or a cache's layout changes


def save_prefix(px: _Prefix, path: str, tag: str):
    arrays = {"tokens": mx.array(px.tokens, mx.int32)}
    for i, rows in enumerate(px.att):
        arrays.update({f"att.{i}.{j}": a for j, a in enumerate(rows)})
    arrays.update({f"head.{j}": a for j, a in enumerate(px.head)})
    snaps = []
    for n, s in enumerate(px.snaps):
        arrays[f"snap.{n}.logits"], arrays[f"snap.{n}.h_last"] = s.logits, s.h_last
        for c, slots in enumerate(s.lin):
            arrays.update({f"snap.{n}.lin.{c}.{k}": a for k, a in enumerate(slots) if a is not None})
        snaps.append([s.pos, s.sticky, [len(slots) for slots in s.lin]])
    tmp = path + ".tmp.safetensors"
    mx.save_safetensors(tmp, arrays, {"format": PREFIX_FORMAT, "tag": tag, "snaps": json.dumps(snaps),
                                      "att": str(len(px.att))})
    os.replace(tmp, path)


def prefix_index(path: str, tag: str):
    """(tokens, snapshot positions) of a saved prefix, or None if it is not one of this model's."""
    try:
        arrays, meta = mx.load(path, return_metadata=True)
        if meta.get("format") != PREFIX_FORMAT or meta.get("tag") != tag:
            return None
        return arrays["tokens"].tolist(), [s[0] for s in json.loads(meta["snaps"])]
    except Exception:
        return None


def load_prefix(path: str) -> _Prefix:
    arrays, meta = mx.load(path, return_metadata=True)
    att = [tuple(arrays[f"att.{i}.{j}"] for j in range(4)) for i in range(int(meta["att"]))]
    head = tuple(arrays[f"head.{j}"] for j in range(4))
    snaps = []
    for n, (pos, sticky, sizes) in enumerate(json.loads(meta["snaps"])):
        lin = [[arrays.get(f"snap.{n}.lin.{c}.{k}") for k in range(size)] for c, size in enumerate(sizes)]
        snaps.append(Snapshot(pos, lin, arrays[f"snap.{n}.logits"], arrays[f"snap.{n}.h_last"], bool(sticky)))
    mx.eval(att, head, [(s.logits, s.h_last, s.lin) for s in snaps])
    return _Prefix(arrays["tokens"].tolist(), att, head, snaps, time.monotonic(), path, False)


class _Slot:
    """One conversation's state: target cache, its tokens, snapshots, the MTP head's cache."""

    def __init__(self, spec, drafter):
        self.cache = spec.make_cache()
        self.tokens: List[int] = []
        self.snaps: List[Snapshot] = []
        self.h_last = None
        self.hcache = drafter.make_cache()
        self.used = 0.0


class Q4Engine:
    """Same contract as ``server.Engine``: ``generate(prompt ids, params,
    on_tokens, cancelled) -> server.GenResult`` on a cache kept across requests."""

    def __init__(self, spec: qwen4.Q4Spec, head: qwen4.Q4MTPHead, tokenizer, eos, k: int = 2,
                 conf: float = 0.35, vocab: int = 65536, max_context: int = 65536, max_snapshots: int = 6,
                 max_slots: int = 2, keep_warm: float = 1800.0, lookup: bool = True, max_prefixes: int = 2,
                 prefill_step: int = PREFILL_STEP):
        self.prefill_step = prefill_step
        self.spec, self.head, self.tokenizer = spec, head, tokenizer
        self.prefixes: List[_Prefix] = []
        self.max_prefixes = max_prefixes
        # saved prefixes: {file: (tokens, snapshot positions)}; ``prefix_store`` sets these
        self.prefix_dir, self.prefix_tag, self.max_prefix_files, self.disk = None, "", 0, {}
        # prompt lookup: drafts copied from the context when the text repeats it (lookup.py)
        self.lookup = lookup
        self.lk, self.lk_policy = SuffixLookup(), LookupPolicy()
        self.eos = set(eos)
        self.k, self.max_context, self.max_snapshots = k, max_context, max_snapshots
        self.max_slots = max_slots
        self.keep_warm, self.last_used, self._one = keep_warm, time.monotonic(), mx.array([1.0])
        self.d = qwen4.Q4MTPDrafter(spec, head, vocab=mx.arange(vocab, dtype=mx.uint32) if vocab else None,
                                    conf=conf)
        self.embed = spec.inner.embed_tokens
        try:
            self.im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
            u = tokenizer.encode("user", add_special_tokens=False)
            self.user_tok = u[0] if len(u) == 1 else None
        except Exception:
            self.im_start = self.user_tok = None
        self.slots: List[_Slot] = []
        self.slot = None
        self.reset()

    # --------------------------------------------------------------- idle
    # macOS unwires the model's buffers about a second after the GPU goes idle, and
    # with little free memory (22-24 GB of model next to the user's apps) compresses
    # them within seconds: the next request then waits 9-66 s (measured) before its
    # first pass. Any GPU work keeps the residency set wired, so the worker runs a
    # one-element op every ``IDLE_TICK`` seconds for ``keep_warm`` seconds after the
    # last request (a tick every 0.5 s: next pass 0.04 s; every 5 s: 0.5 s; none: 9 s).
    IDLE_TICK = 0.5

    def idle(self):
        if self.keep_warm < 0 or time.monotonic() - self.last_used < self.keep_warm:
            mx.eval(self._one + 1)
        if self.prefix_dir is not None:   # between requests: a new or changed system prompt goes to disk
            for px in self.prefixes:
                if px.dirty:
                    self._save_prefix(px)
                    break

    def prefix_store(self, directory, tag: str, max_files: int = 4):
        """Keep the system prompts in ``directory`` too, so that they survive a restart
        and more of them than fit in memory stay one file read away. ``tag`` names the
        model the states belong to (weights, requantization, head)."""
        self.prefix_dir, self.prefix_tag, self.max_prefix_files = Path(directory), tag, max_files
        self.prefix_dir.mkdir(parents=True, exist_ok=True)
        self.disk = {}
        for f in sorted(self.prefix_dir.glob("*.safetensors"), key=lambda f: f.stat().st_mtime):
            if not f.name.endswith(".tmp.safetensors"):
                ix = prefix_index(str(f), tag)
                if ix is not None:
                    self.disk[str(f)] = ix

    def _save_prefix(self, px: _Prefix):
        import hashlib

        if px.file is None:
            h = hashlib.sha1((self.prefix_tag + ",".join(map(str, px.tokens))).encode()).hexdigest()[:16]
            px.file = str(self.prefix_dir / f"{h}.safetensors")
        try:
            save_prefix(px, px.file, self.prefix_tag)
            self.disk[px.file] = (list(px.tokens), [s.pos for s in px.snaps])
        except Exception as e:   # a full disk must not take the server down
            print(f"[serve] could not save a system prompt: {e}", file=sys.stderr, flush=True)
        px.dirty = False
        loaded = {p.file for p in self.prefixes}
        old = sorted((f for f in self.disk if f not in loaded and os.path.exists(f)), key=os.path.getmtime)
        while len(self.disk) > self.max_prefix_files and old:
            f = old.pop(0)
            os.remove(f)
            del self.disk[f]

    def _keep_prefix(self, px: _Prefix):
        self.prefixes.append(px)
        while len(self.prefixes) > self.max_prefixes:
            out = min(self.prefixes, key=lambda p: p.used)
            if out.dirty and self.prefix_dir is not None:
                self._save_prefix(out)
            self.prefixes.remove(out)

    def _trim_slots(self, need: int):
        """Keep at most ``max_context`` tokens across slots when the active one is
        about to hold ``need``: the attention caches are 28 KB per token (1.5 GB for
        a 53k-token conversation), so the least recently used other slots go first."""
        total = need + sum(len(sl.tokens) for sl in self.slots if sl is not self.slot)
        for sl in sorted((sl for sl in self.slots if sl is not self.slot and sl.tokens), key=lambda sl: sl.used):
            if total <= self.max_context:
                break
            total -= len(sl.tokens)
            self.slots[self.slots.index(sl)] = _Slot(self.spec, self.d)

    @staticmethod
    def _shrink(c):
        """Give back attention-cache rows far past the kept length (a conversation
        that was cut back, e.g. compacted by the client)."""
        for kv in (c[0], c[1]):
            if kv.keys is not None and kv.keys.shape[2] - kv.offset > 2 * qwen4.KV_STEP:
                n = max(1, -(-kv.offset // qwen4.KV_STEP)) * qwen4.KV_STEP
                kv.keys, kv.values = mx.contiguous(kv.keys[..., :n, :]), mx.contiguous(kv.values[..., :n, :])
                mx.eval(kv.keys, kv.values)

    # ------------------------------------------------------------ session
    # Slots: a client like opencode interleaves a small request with a different
    # prompt (the session title) with its 11k-token agent prompt; with one cache the
    # small one would throw the big one away. Each request takes the slot that
    # already holds the longest prefix of its prompt, else an empty or the least
    # recently used one. The engine's attributes are the active slot's.
    def _activate(self, slot: _Slot):
        self.slot = slot
        self.cache, self.tokens, self.snaps, self.h_last = slot.cache, slot.tokens, slot.snaps, slot.h_last
        self.d.cache = slot.hcache
        self.d.n_chain, self.d.consumed = 0, False

    def _store(self):
        sl = self.slot
        sl.cache, sl.tokens, sl.snaps, sl.h_last, sl.hcache = self.cache, self.tokens, self.snaps, self.h_last, self.d.cache
        sl.used = time.monotonic()

    def reset(self):
        """Empty the active slot (all slots before the first request)."""
        fresh = _Slot(self.spec, self.d)
        if self.slot is None:
            self.slots = [fresh]
        else:
            self.slots[self.slots.index(self.slot)] = fresh
        self._activate(fresh)

    def _choose_slot(self, prompt, use_cache: bool, S0=None) -> Optional[Snapshot]:
        """Activate the slot for ``prompt`` and return its reuse point. ``S0``: where
        the prompt's first user turn starts (the end of its system prompt)."""
        self._store()
        best, best_snap = None, None
        px, px_snap = None, None
        if use_cache:
            for sl in self.slots:
                sn = self.reuse_point(prompt, sl.tokens, sl.snaps)
                # a few shared tokens (the template's preamble) are not worth another conversation's cache
                if sn is not None and sn.pos >= MIN_REUSE and (best_snap is None or sn.pos > best_snap.pos):
                    best, best_snap = sl, sn
            for p in self.prefixes:
                sn = self.reuse_point(prompt, p.tokens, p.snaps)
                if sn is not None and (px_snap is None or sn.pos > px_snap.pos):
                    px, px_snap = p, sn
            # (not for a conversation that goes on: its slot already reaches past the system prompt)
            if self.disk and (best_snap is None or S0 is None or best_snap.pos < S0):
                # a saved one that reaches further than what is in memory
                loaded, far, far_file = {p.file for p in self.prefixes}, px_snap.pos if px_snap else 0, None
                for f, (toks, poss) in self.disk.items():
                    if f in loaded:
                        continue
                    lcp = next((i for i, (x, y) in enumerate(zip(toks, prompt)) if x != y), min(len(toks), len(prompt)))
                    pos = max((q for q in poss if q <= lcp), default=0)
                    if pos >= far + MIN_REUSE:
                        far, far_file = pos, f
                if far_file is not None:
                    try:
                        px = load_prefix(far_file)
                        os.utime(far_file)
                        self._keep_prefix(px)
                        px_snap = next(s for s in px.snaps if s.pos == far)
                    except Exception as e:
                        print(f"[serve] could not load a saved system prompt: {e}", file=sys.stderr, flush=True)
                        self.disk.pop(far_file, None)
        # a kept system prompt that reaches further than any conversation: start from a copy of it
        from_prefix = px_snap is not None and (best_snap is None or px_snap.pos >= best_snap.pos + MIN_REUSE)
        if from_prefix or best is None:
            empty = [sl for sl in self.slots if not sl.tokens]
            if empty:
                best = empty[0]
            elif len(self.slots) < self.max_slots:
                best = _Slot(self.spec, self.d)
                self.slots.append(best)
            else:
                best = min(self.slots, key=lambda sl: sl.used)
        self._activate(best)
        if from_prefix:
            self._load_prefix(px, px_snap)
            return px_snap
        return best_snap

    # --------------------------------------------------- kept system prompts
    @staticmethod
    def _rows(c, n: int) -> tuple:
        """Copies of the first ``n`` rows of an attention cache (KV cache, indexer cache)."""
        return tuple(mx.contiguous(a[..., :n, :]) for a in (c[0].keys, c[0].values, c[1].keys, c[1].values))

    @staticmethod
    def _set_rows(c, rows: tuple, n: int):
        # The slot may share these arrays with the prefix: its first append makes its own
        # buffer (the cache grows by concatenation), so the prefix's rows are never written.
        for kv, k, v in ((c[0], rows[0], rows[1]), (c[1], rows[2], rows[3])):
            kv.keys, kv.values, kv.offset = k, v, n

    def _load_prefix(self, px: _Prefix, snap: Snapshot):
        """Make the active slot hold ``px``'s first ``snap.pos`` tokens (``_restore(snap)``
        then sets the recurrent states)."""
        self.reset()
        P = snap.pos
        cut = (lambda rows, n: rows) if P == len(px.tokens) else \
            (lambda rows, n: tuple(mx.contiguous(a[..., :n, :]) for a in rows))
        it = iter(px.att)
        for c in self.cache:
            if not isinstance(c, qwen4.Q4Cache):
                self._set_rows(c, cut(next(it), P), P)
        self._set_rows(self.d.cache, cut(px.head, P - 1), P - 1)
        self.tokens.extend(px.tokens[:P])
        self.snaps[:] = [s for s in px.snaps if s.pos <= P]
        px.used = time.monotonic()

    def _freeze(self, P: int):
        """Keep the system prompt the active slot has just read (its first ``P`` tokens)."""
        if P < MIN_PREFIX or self.max_prefixes <= 0 or len(self.tokens) != P:
            return
        snaps = sorted((s for s in self.snaps if s.pos <= P), key=lambda s: s.pos)[-5:]   # ~65 MB each
        file = None
        for px in self.prefixes:
            if px.tokens == self.tokens:
                if {s.pos for s in snaps} <= {s.pos for s in px.snaps}:
                    px.used = time.monotonic()
                    return
                # this read has stops the kept one lacks: it replaces it (rows and snapshots as one set)
                self.prefixes.remove(px)
                file = px.file
                break
        att = [self._rows(c, P) for c in self.cache if not isinstance(c, qwen4.Q4Cache)]
        head = self._rows(self.d.cache, P - 1)
        mx.eval(att, head)
        self._keep_prefix(_Prefix(list(self.tokens), att, head, snaps, time.monotonic(), file))

    def _extra_cuts(self, prompt, P: int, S0) -> set:
        """Positions in ``prompt[P:S0]`` worth a snapshot when its system prompt is
        long: the starts of its messages, and the points where it stops matching a
        kept system prompt (the next prompt that shares that much restarts there)."""
        if S0 is None or S0 < MIN_PREFIX or self.max_prefixes <= 0 or P >= S0:
            return set()
        cuts = {i for i in range(P + SNAP_GAP, S0 - SNAP_GAP) if prompt[i] == self.im_start and i >= MIN_PREFIX // 2}
        for toks in [px.tokens for px in self.prefixes] + [t for f, (t, _) in self.disk.items()]:
            c = next((i for i, (a, b) in enumerate(zip(toks, prompt)) if a != b), min(len(toks), len(prompt)))
            if c < len(toks) and MIN_PREFIX // 2 <= c < S0 - SNAP_GAP and c > P + SNAP_GAP:
                cuts.add(c)
        return cuts

    def _snapshot(self, logits, sticky: bool = False):
        pos = len(self.tokens)
        if pos == 0:
            return
        for s in self.snaps:
            if s.pos == pos:
                s.sticky = s.sticky or sticky
                return
        assert self.d.cache[0].offset == pos - 1, (self.d.cache[0].offset, pos)
        lin = []
        for c in self.cache:
            if isinstance(c, qwen4.Q4Cache):
                c.materialize()
                lin.append(list(c.cache))
        logits = logits.astype(mx.float32)  # a copy: a row view would pin the pass's [T, V] logits
        h_last = mx.contiguous(self.h_last)
        mx.eval(logits, h_last, lin)
        self.snaps.append(Snapshot(pos, lin, logits, h_last, sticky))
        while len(self.snaps) > self.max_snapshots:  # drop the shortest that is not the system prompt's
            loose = [s for s in self.snaps if not s.sticky] or self.snaps
            self.snaps.remove(min(loose, key=lambda s: s.pos))

    @staticmethod
    def reuse_point(prompt: List[int], tokens: List[int], snaps: List[Snapshot]) -> Optional[Snapshot]:
        """The longest snapshot whose tokens are a prefix of ``prompt``."""
        lcp = 0
        for a, b in zip(tokens, prompt):
            if a != b:
                break
            lcp += 1
        ok = [s for s in snaps if s.pos <= lcp]
        return max(ok, key=lambda s: s.pos) if ok else None

    def _restore(self, snap: Optional[Snapshot]):
        if snap is None:
            self.reset()
            return
        P = snap.pos
        it = iter(snap.lin)
        for c in self.cache:
            if isinstance(c, qwen4.Q4Cache):
                c.cache = list(next(it))
                c.pend = c.pend_ple = c.pend_hist = c.defer = None
            else:
                assert c[0].offset == len(self.tokens), (c[0].offset, len(self.tokens))
                c.trim(c[0].offset - P)
        del self.tokens[P:]
        self.h_last = snap.h_last
        # MTP head entry i is the pair (hidden_i, token_{i+1}): the reused prefix holds P - 1 of them
        hc = self.d.cache
        hc.trim(hc[0].offset - (P - 1))
        for c in [c for c in self.cache if not isinstance(c, qwen4.Q4Cache)] + [hc]:
            self._shrink(c)
        self.snaps[:] = [s for s in self.snaps if s.pos <= P]

    def _prefill(self, prompt, P, L, B, S0=None, extra=(), keep=True):
        """Read ``prompt[P:L]`` in chunks that end at ``S0`` (the first user turn: the
        end of the system prompt and tools, which a new conversation of the same
        client shares), ``B`` (the last ``<|im_start|>``), ``L`` and the ``extra``
        positions inside the system prompt; snapshot there and feed the MTP head
        its pairs. Returns the last logits."""
        cuts = sorted({x for x in (S0, B, L, *extra) if x is not None and P < x <= L})
        s, logits = P, None
        while s < L:
            e = min(s + self.prefill_step, next(c for c in cuts if c > s))
            if e < L:
                # the next chunk's n-gram rows come off the SSD while the GPU runs this one
                self.spec.ahead(prompt[max(0, e - 4):e], prompt[e:min(e + self.prefill_step, next(c for c in cuts if c > e))])
            out = self.spec.forward(mx.array(prompt[s:e], mx.uint32), self.cache, last_logits_only=True)
            self.spec.commit(self.cache, e - s)
            # head pairs (hidden_{i-1}, token_i) for the tokens of this chunk
            if self.h_last is not None:
                hid, toks = mx.concatenate([self.h_last[None], out.hidden[:-1]]), prompt[s:e]
            else:
                hid, toks = out.hidden[:-1], prompt[s + 1:e]
            if toks:
                self.head(self.embed(mx.array(toks, mx.int32)[None]), hid[None], self.d.cache)
            self.h_last = out.hidden[-1]
            logits = out.logits[-1]
            mx.eval(logits, self.h_last, [c.state for c in self.cache], self.d.cache.state)
            self.tokens += prompt[s:e]
            if e in cuts:
                self._snapshot(logits, sticky=e == S0 or e in extra)
                if e == S0 and keep:
                    self._freeze(S0)
            s = e
        return logits

    def _pick(self, logits, sp) -> int:
        if sp.temperature <= 0:
            return mx.argmax(logits, axis=-1).item()
        return mx.random.categorical(S.filtered_logits(logits[None], sp))[0].item()

    # ----------------------------------------------------------- generate
    def generate(self, prompt: List[int], params: S.GenParams,
                 on_tokens: Callable[[List[int]], bool] = lambda t: False,
                 cancelled: Callable[[], bool] = lambda: False) -> S.GenResult:
        try:
            return self._generate(prompt, params, on_tokens, cancelled)
        except BaseException:
            self.reset()  # the cache may be half-updated
            raise
        finally:
            self.last_used = time.monotonic()

    def _generate(self, prompt, params, on_tokens, cancelled):
        L = len(prompt)
        if L == 0:
            raise S.RequestError("empty prompt")
        if L >= self.max_context:
            raise S.ContextError(L, self.max_context)
        budget = self.max_context - L
        max_new = budget if params.max_tokens is None or params.max_tokens < 0 else min(params.max_tokens, budget)
        sp = params.sampling
        sample = sp.temperature > 0
        if sp.seed is not None and sp.seed >= 0:
            mx.random.seed(sp.seed)

        mx.synchronize()
        t0 = time.perf_counter()
        S0 = next((i for i in range(1, L - 1) if prompt[i] == self.im_start and prompt[i + 1] == self.user_tok),
                  None) if self.user_tok is not None else None
        snap = self._choose_slot(prompt, params.cache_prompt, S0)
        self._restore(snap)
        P = len(self.tokens)
        # Also snapshot before the generation prompt (the last <|im_start|>): the next
        # turn re-renders this assistant turn and may tokenize its start differently.
        B = max((i for i in range(P + 1, L) if prompt[i] == self.im_start), default=None)
        last_logits = snap.logits if snap is not None and snap.pos == L else None
        self._trim_slots(L)
        if P < L:
            extra = self._extra_cuts(prompt, P, S0) if params.cache_prompt else set()
            last_logits = self._prefill(prompt, P, L, B, S0, extra, params.cache_prompt)
            if L - P >= 512:
                mx.clear_cache()  # chunk-sized buffers (up to CACHE_LIMIT) that decoding never reuses
        res = S.GenResult([], L, P, 0.0, 0.0)
        if max_new <= 0:
            res.prompt_s = time.perf_counter() - t0
            self._store()
            return res
        last = self._pick(last_logits, sp)
        lk, pol = (self.lk, self.lk_policy) if self.lookup and self.k > 0 else (None, None)
        if lk:
            lk.start(prompt)
            lk.extend([last])
            pol.expect = -1
        d = self.d
        d.pend_h, d.pend_tok, d.n_chain, d.consumed = self.h_last[None], [], 0, False
        t1 = time.perf_counter()
        res.prompt_s = t1 - t0

        res.tokens = [last]
        res.hit_eos = last in self.eos
        res.stopped = bool(on_tokens([last]))
        done = res.hit_eos or res.stopped or max_new <= 1
        end_logits = None
        while not done:
            if cancelled():
                res.cancelled = True
                break
            kk = min(self.k, max_new - len(res.tokens) - 1)
            # what followed the longest earlier occurrence of the text's end
            cont, mlen, src = lk.find(min(kk and pol.DEPTH, max_new - len(res.tokens) - 1)) if lk else ([], 0, -1)
            from_lk = False
            if cont and pol.kind(mlen, src) == "streak":
                # the model has been copying from here: no need to ask the head
                j = pol.depth(len(cont), "streak")
                if j:
                    drafts, from_lk = mx.array(cont[:j], mx.uint32), True
            if not from_lk:
                def first(d1, p1):
                    # the head agrees with the first copied token: maybe send the copy instead of its drafts
                    if cont[0] != d1:
                        return None
                    j = pol.depth(len(cont), pol.kind(mlen, src), p1)
                    return cont[:j] if j else None
                drafts = d.draft(last, kk, first if cont else None).astype(mx.uint32)
                from_lk = d.alt
            out = self.spec.forward(mx.concatenate([mx.array([last], mx.uint32), drafts]), self.cache)
            if sample:
                # exact speculative sampling with a deterministic proposal: accept draft i w.p. p_i(d_i)
                accept, fix, bonus = S.sample_verify(out.logits, drafts, None, sp)
                mx.eval([a for a in (accept, fix, bonus, drafts) if a is not None])
                drafts = drafts.tolist()
                acc = accept.tolist() if accept is not None else []
                n = acc.index(False) if False in acc else len(drafts)
                nxt = fix[n].item() if n < len(drafts) else bonus.item()
            else:
                target = mx.argmax(out.logits, axis=-1)
                mx.eval(target, drafts)
                target, drafts = target.tolist(), drafts.tolist()
                n = 0
                while n < len(drafts) and drafts[n] == target[n]:
                    n += 1
                nxt = target[n]
            new = drafts[:n] + [nxt]
            n_keep = n + 1
            j = next((i for i, t in enumerate(new) if t in self.eos), None)
            if j is not None:
                # stop at EOS; don't let the cache consume accepted drafts after it
                new, n_keep, res.hit_eos = new[: j + 1], j + 1, True
            self.spec.commit(self.cache, n_keep, out)
            d.commit(out, n_keep - 1)
            self.tokens += [last] + drafts[: n_keep - 1]
            self.h_last = out.hidden[n_keep - 1]
            end_logits = out.logits[n_keep - 1]

            res.rounds += 1
            res.draft_n += len(drafts)
            res.draft_accepted += n
            if lk:
                pol.update(cont, mlen, src, new, from_lk, len(drafts), n)
                lk.extend(new)
                if from_lk:
                    res.lookup_rounds += 1
                    res.lookup_n += len(drafts)
                    res.lookup_accepted += n
            new = new[: max_new - len(res.tokens)]
            res.tokens += new
            last = nxt
            if on_tokens(new):
                res.stopped = True
            done = res.hit_eos or res.stopped or len(res.tokens) >= max_new
        if end_logits is not None:
            # give the head the pairs it has not seen yet, so its cache matches the snapshot
            if d.pend_tok:
                self.head(self.embed(mx.array(d.pend_tok, mx.int32)[None]), d.pend_h[None, :-1], d.cache)
                d.pend_h, d.pend_tok = d.pend_h[-1:], []
            mx.eval(d.cache.state)
            self._snapshot(end_logits)
        self._store()
        res.gen_s = time.perf_counter() - t1
        return res


# =========================================================================
# HTTP: server.Handler + thinking default + Ollama's API


def _iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


class Q4Handler(S.Handler):
    server_version = "mlx_spec_q4"

    # ---------------------------------------------------------- OpenAI
    def handle_generate(self, kind, body):
        if kind == "chat":
            self._think_default(body)
        super().handle_generate(kind, body)

    def _think_default(self, body):
        kw = dict(body.get("chat_template_kwargs") or {})
        if "enable_thinking" not in kw and body.get("reasoning_effort") is None:
            kw["enable_thinking"] = bool(self.app.think)
        body["chat_template_kwargs"] = kw

    # ---------------------------------------------------------- Ollama
    def _details(self):
        return {"parent_model": "", "format": "mlx", "family": "qwen4", "families": ["qwen4"],
                "parameter_size": "35B", "quantization_level": self.app.quant}

    def _model_entry(self):
        app = self.app
        return {"name": app.model_name, "model": app.model_name, "modified_at": app.started,
                "size": app.size, "digest": app.digest, "details": self._details()}

    def do_GET(self):
        app = self.app
        if self.path_is("", "/"):
            data = b"Ollama is running"  # what Ollama answers; some clients probe it
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path_is("/props"):
            return self.send_json(200, {
                "model_path": app.model_name, "total_slots": 1, "build_info": S.FINGERPRINT,
                "default_generation_settings": {"n_ctx": app.max_context},
                "memory_gb": {"active": round(mx.get_active_memory() / 1e9, 2), "cache": round(mx.get_cache_memory() / 1e9, 2),
                              "peak": round(mx.get_peak_memory() / 1e9, 2)}})
        if self.path_is("/api/version"):
            return self.send_json(200, {"version": "0.40.18"})
        if self.path_is("/api/tags"):
            return self.send_json(200, {"models": [self._model_entry()]})
        if self.path_is("/api/ps"):
            m = self._model_entry()
            m.update(expires_at="2999-01-01T00:00:00Z", size_vram=app.size, context_length=app.max_context)
            return self.send_json(200, {"models": [m] if app.worker.ready.is_set() else []})
        super().do_GET()

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        if not self.path_is("/api/chat", "/api/generate", "/api/show"):
            return super().do_POST()
        try:
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) if n else b"{}")
            except json.JSONDecodeError as e:
                raise S.RequestError(f"invalid JSON: {e}")
            if self.path_is("/api/show"):
                return self.send_json(200, {
                    "modelfile": f"# served by mlx_spec\nFROM {self.app.model_name}\n", "parameters": "",
                    "template": "{{ .Prompt }}", "details": self._details(),
                    "model_info": {"general.architecture": "qwen4", "general.parameter_count": 35_000_000_000,
                                   "qwen4.context_length": self.app.max_context},
                    "capabilities": ["completion", "tools", "thinking"], "modified_at": self.app.started})
            self.ollama_generate(body, chat=self.path_is("/api/chat"))
        except S.RequestError as e:
            self.send_json(e.code, {"error": str(e)})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def ollama_generate(self, body, chat: bool):
        app = self.app
        name = body.get("model") or app.model_name
        if not app.worker.ready.is_set() or app.worker.engine is None:
            raise S.RequestError("model is loading", "unavailable_error", 503)
        eng = app.worker.engine
        opts = body.get("options") or {}
        # Ollama's request -> the OpenAI-style body server.py parses
        ob = {k: opts[k] for k in ("temperature", "top_k", "top_p", "min_p", "seed", "stop") if k in opts}
        if opts.get("num_predict") is not None:
            ob["max_tokens"] = opts["num_predict"]
        think = body.get("think")
        ob["chat_template_kwargs"] = {"enable_thinking": bool(app.think if think is None else think)}
        if chat:
            messages = body.get("messages") or []
            if not messages:  # a load request
                return self.send_json(200, {"model": name, "created_at": _iso(), "done": True, "done_reason": "load",
                                            "message": {"role": "assistant", "content": ""}})
            ob["messages"] = [{k: v for k, v in m.items() if k != "images"} for m in messages]
            if body.get("tools"):
                ob["tools"] = body["tools"]
        else:
            if not body.get("prompt"):
                return self.send_json(200, {"model": name, "created_at": _iso(), "response": "", "done": True,
                                            "done_reason": "load"})
            if body.get("raw"):
                ob["prompt"] = body["prompt"]
            else:
                ob["messages"] = ([{"role": "system", "content": body["system"]}] if body.get("system") else []) \
                    + [{"role": "user", "content": body["prompt"]}]
        if body.get("format"):
            raise S.RequestError("'format' (structured output) is not supported by this server")
        params = S.parse_gen_params(ob, app.defaults)
        stop = S.parse_stop(ob)
        if "messages" in ob:
            ids, think_mode, tools = S.render_chat(eng.tokenizer, ob)
        else:
            ids, think_mode, tools = S.render_completion(eng.tokenizer, ob), None, None
        if len(ids) >= eng.max_context:
            raise S.ContextError(len(ids), eng.max_context)
        job = app.worker.submit(S.Job(ids, params, stop, think_mode, tools))
        stream = body.get("stream", True)

        def piece(val=None, done=None):
            o = {"model": name, "created_at": _iso()}
            content = val["content"] if val else ""
            if chat:
                msg = {"role": "assistant", "content": content}
                if val and val["reasoning"]:
                    msg["thinking"] = val["reasoning"]
                if val and val["tool_calls"]:
                    msg["tool_calls"] = [{"function": {"name": c["function"]["name"],
                                                       "arguments": json.loads(c["function"]["arguments"] or "{}")}}
                                         for c in val["tool_calls"]]
                o["message"] = msg
            else:
                o["response"] = content
                if val and val["reasoning"]:
                    o["thinking"] = val["reasoning"]
            o["done"] = done is not None
            if done is not None:
                res, reason = done
                o.update(done_reason="stop" if reason in ("stop", "tool_calls") else "length",
                         total_duration=int(1e9 * (res.prompt_s + res.gen_s)), load_duration=0,
                         prompt_eval_count=res.n_prompt, prompt_eval_duration=int(1e9 * res.prompt_s),
                         eval_count=len(res.tokens), eval_duration=int(1e9 * res.gen_s))
            return o

        first = job.events.get()
        if first[0] == "error":
            raise first[1]
        if not stream:
            ev = first
            while ev[0] != "done":
                if ev[0] == "error":
                    raise ev[1]
                ev = job.events.get()
            res, reason, ts = ev[1]
            return self.send_json(200, piece({"content": ts.content, "reasoning": ts.reasoning,
                                              "tool_calls": ts.tool_calls}, (res, reason)))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self._cors()
        self.end_headers()
        try:
            ev = first
            while True:
                if ev[0] == "error":
                    self._chunk(json.dumps({"error": str(ev[1])}).encode() + b"\n")
                    break
                if ev[0] == "delta":
                    self._chunk(json.dumps(piece(ev[1]), ensure_ascii=False).encode() + b"\n")
                if ev[0] == "done":
                    res, reason, ts = ev[1]
                    self._chunk(json.dumps(piece(None, (res, reason)), ensure_ascii=False).encode() + b"\n")
                    break
                ev = job.events.get()
            self._chunk(b"")
        except (BrokenPipeError, ConnectionResetError, OSError):
            job.cancelled = True  # the worker stops after the current round
            self.close_connection = True


class Q4App(S.App):
    def __init__(self, *args, think=False, quant="oQ4e", size=0, **kw):
        super().__init__(*args, **kw)
        self.think, self.quant, self.size = think, quant, size
        self.started = _iso()
        self.digest = "0" * 64


def make_server(app: Q4App, host: str, port: int):
    handler = type("BoundQ4Handler", (Q4Handler,), {"app": app})
    srv = S._Server((host, port), handler)
    srv.daemon_threads = True
    return srv


# =========================================================================
# CLI


def add_args(p: argparse.ArgumentParser):
    p.add_argument("--model", default=DEFAULT_MODEL, help="MLX Qwen4 checkpoint dir")
    p.add_argument("--tokenizer", default=DEFAULT_TOK)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8082)
    p.add_argument("--alias", default="qwen4", help="model name reported to clients")
    p.add_argument("--max-context", type=int, default=65536, help="prompt + generated tokens")
    p.add_argument("--dense", default="all=6", help='requantize dense matrices at load ("" keeps the 8-bit ones; '
                   "see notes/qwen4.md)")
    p.add_argument("--k", type=int, default=2, help="MTP drafts per round (0: plain decoding)")
    p.add_argument("--conf", type=float, default=0.35, help="draft confidence gate")
    p.add_argument("--no-lookup", action="store_true", help="no drafts copied from the context (prompt lookup)")
    p.add_argument("--mtp-head", default="auto", help='replacement MTP head tensors (scripts/q4_fetch_head.py); '
                   '"auto": models/mtp-heads/qwen4-chaintuned-v3.safetensors when present, "stock": the checkpoint\'s')
    p.add_argument("--vocab", type=int, default=65536, help="rows of the draft head")
    p.add_argument("--snapshots", type=int, default=6, help="prompt-cache snapshots kept per slot (~65 MB each)")
    p.add_argument("--prefill-chunk", type=int, default=PREFILL_STEP, help="tokens per prompt-reading pass "
                   "(512: 5%% slower, 0.8 GB less memory while reading)")
    p.add_argument("--prefixes", type=int, default=2, help="long system prompts kept for new conversations "
                   "(~0.5 GB each for opencode's 11k tokens; 0: none)")
    p.add_argument("--prefix-files", type=int, default=4, help="of those, how many are also kept on disk "
                   "(~/.cache/mlx_spec/prefixes, ~0.5 GB each; they survive a restart; 0: none)")
    p.add_argument("--slots", type=int, default=2, help="conversations cached at once (KV cache ~25 KB per token each)")
    p.add_argument("--think", action="store_true", help="thinking on unless a request turns it off")
    p.add_argument("--temp", type=float, default=0.0, help="default temperature when a request sets none "
                   "(0 = greedy)")
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--min-p", type=float, default=0.05)
    p.add_argument("--keep-warm", type=float, default=1800.0,
                   help="seconds after the last request during which the model is kept wired in memory "
                        "(idle, macOS compresses it and the next request waits up to a minute); -1: always, 0: never")
    p.add_argument("--no-fast", action="store_true", help="stock MLX ops instead of the hand-written kernels")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--verbose", action="store_true", help="log every HTTP request")


def build_engine(a) -> Q4Engine:
    from mlx_lm.tokenizer_utils import load as load_tokenizer

    model, config, store, raw = qwen4.load(a.model)
    mx.set_cache_limit(CACHE_LIMIT)
    spec = qwen4.Q4Spec(model)
    head = qwen4.load_mtp_head(spec, raw, tuned=a.mtp_head)
    print(f"[serve] MTP head: {head.tuned or 'the checkpoint\'s own'}", file=sys.stderr, flush=True)
    if a.dense:
        saved = qwen4.requantize(model, a.dense, head)
        print(f"[serve] requantized {a.dense}: {saved / 1e6:.0f} MB fewer weight bytes", file=sys.stderr, flush=True)
    qwen4.compile_layers(spec)
    if not a.no_fast:
        q4_fast.install(spec)
        head.install_fast()
    tok = load_tokenizer(Path(a.tokenizer))
    eos = set(tok.eos_token_ids)
    try:
        e = json.loads((Path(a.model) / "generation_config.json").read_text()).get("eos_token_id")
        eos |= set(e if isinstance(e, list) else [e] if e is not None else [])
    except Exception:
        pass
    for s in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(s)
        if isinstance(i, int) and i >= 0:
            eos.add(i)
    eng = Q4Engine(spec, head, tok, eos, k=a.k, conf=a.conf, vocab=a.vocab, max_context=a.max_context,
                   max_snapshots=a.snapshots, max_slots=a.slots, keep_warm=a.keep_warm, lookup=not a.no_lookup,
                   max_prefixes=a.prefixes, prefill_step=a.prefill_chunk)
    if a.prefixes > 0 and a.prefix_files > 0:
        import hashlib

        # the saved states belong to these weights as loaded: checkpoint files, requantization, head
        ident = [str(Path(a.model).resolve()), a.dense, head.tuned or "", PREFIX_FORMAT]
        ident += [f"{f.name}:{f.stat().st_size}" for f in sorted(Path(a.model).glob("*.safetensors"))]
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mlx_spec" / "prefixes"
        eng.prefix_store(cache, hashlib.sha1("|".join(ident).encode()).hexdigest()[:16], a.prefix_files)
    if not a.no_warmup:
        # compiles the kernel variants (1-3 rows, with and without a rollback) before the first request
        ids = tok.encode("<|im_start|>user\nCount from one to twenty in words.<|im_end|>\n<|im_start|>assistant\n"
                         "<think></think>", add_special_tokens=False)
        eng.generate(ids, S.GenParams(max_tokens=48, sampling=S.SamplingParams(temperature=0.0)))
        eng.generate(ids, S.GenParams(max_tokens=24, sampling=S.SamplingParams(temperature=0.7, seed=0)))
        eng.reset()
    return eng


def serve(a):
    t0 = time.time()
    print(f"[serve] loading {a.model} ...", file=sys.stderr, flush=True)
    worker = S.Worker(lambda: build_engine(a), tick=Q4Engine.IDLE_TICK if a.keep_warm else 0.0)
    defaults = S.SamplingParams(a.temp, a.top_k, a.top_p, a.min_p)
    size = sum(f.stat().st_size for f in Path(a.model).glob("*.safetensors"))
    app = Q4App(worker, a.alias, f"mtp:k={a.k}:conf={a.conf}:vocab={a.vocab}", a.max_context, defaults,
                verbose=a.verbose, think=a.think, quant="oQ4e" + (f" ({a.dense})" if a.dense else ""), size=size)
    srv = make_server(app, a.host, a.port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[serve] listening on http://{a.host}:{a.port} (OpenAI: /v1, Ollama: /api; 503 until loaded)",
          file=sys.stderr, flush=True)
    worker.ready.wait()
    if worker.error is not None:
        srv.shutdown()
        sys.exit(1)
    print(f"[serve] ready in {time.time() - t0:.0f}s: model '{a.alias}', max context {a.max_context}",
          file=sys.stderr, flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
