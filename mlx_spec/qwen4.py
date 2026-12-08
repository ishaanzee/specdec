"""Qwen4-35B-A3B (mlx-lm ``qwen4_exp``) for speculative decoding.

What this adds on top of mlx-lm's port (PR #2140):

* ``load(path)``: builds the model without the 20.5B-row n-gram embedding
  table in GPU memory. The table (~13 GB at 4 bits) stays in the safetensors
  files; each step reads the 16 rows per token it needs through ``np.memmap``
  (``NgramStore``) and dequantizes them on the GPU. The rest of the model is
  ~22 GB, which leaves room on a 36 GB Mac.
* Rollback caches: ``Q4Cache`` for the 30 gated-delta layers (and the PLE
  layer's conv window / n-gram history), ``CacheList`` trim for the 10
  attention layers. ``Q4Spec.commit(cache, n_keep)`` keeps the first
  ``n_keep`` tokens of the last pass.
* ``Q4Spec.forward``: logits plus the pre-mixer multi-stream hidden state
  ``[T, hc * d]`` (what the MTP head reads).
* ``Q4MTPHead`` / ``load_mtp_head``: the checkpoint's MTP layer (vLLM
  ``Qwen4ExpMultiTokenPredictor``, Ollama ``qwen4_exp/mtp.go``).
"""

from __future__ import annotations

import glob
import json
import mmap
import os
import struct
import threading
from pathlib import Path
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.kernels.gated_delta import gated_delta_kernel
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import compute_g, gated_delta_ops, normalize_qk
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp import checkpoint as C4
from mlx_lm.models.qwen4_exp import layers as L4
from mlx_lm.utils import _get_classes, infer_quant_config, load_config

from . import q4_fast, q4_io
from .model import ForwardOutput

NGRAM_KEY = ".ple.ple_embedding.ngram_embedding."


# ---------------------------------------------------------------- safetensors
_NP = {"U32": np.uint32, "BF16": np.uint16, "F16": np.float16, "F32": np.float32,
       "I64": np.int64, "I32": np.int32, "U8": np.uint8}


def _header(path: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def _memmap(path: str, meta: dict, base: int) -> np.ndarray:
    a, b = meta["data_offsets"]
    return np.memmap(path, dtype=_NP[meta["dtype"]], mode="r", offset=base + a,
                     shape=tuple(meta["shape"]))


def _to_mx(a: np.ndarray, st_dtype: str) -> mx.array:
    if st_dtype == "BF16":
        return mx.view(mx.array(np.ascontiguousarray(a)), mx.bfloat16)
    return mx.array(np.ascontiguousarray(a))


# ------------------------------------------------------------- n-gram on SSD
class NgramStore:
    """The quantized n-gram table as memory maps over the checkpoint shards.

    The checkpoint stores the 16 per-head tables back to back, cut into 128
    equal row shards (``...ngram_embedding.shards.{i}.{weight,scales,biases}``)
    plus one ``weight_scale`` that multiplies scales and biases (mlx-lm's
    sanitize does the same at load).
    """

    def __init__(self, model_dir: Path, prefix: str):
        idx = json.load(open(model_dir / "model.safetensors.index.json"))["weight_map"]
        headers = {}
        parts = {}
        ws = None
        for k, f in idx.items():
            if not k.startswith(prefix):
                continue
            path = str(model_dir / f)
            if path not in headers:
                headers[path] = _header(path)
            h, base = headers[path]
            rest = k[len(prefix):]
            if rest == "weight_scale":
                m = h[k]
                ws = np.array(_memmap(path, m, base)).astype(np.float32)
                if m["dtype"] == "BF16":
                    ws = (np.array(_memmap(path, m, base)).astype(np.uint32) << 16).view(np.float32)
                continue
            _, i, name = rest.split(".")
            parts.setdefault(int(i), {})[name] = (path, h[k], base)
        n = len(parts)
        self.w, self.s, self.b = [], [], []
        for i in range(n):
            p = parts[i]
            self.w.append(_memmap(*p["weight"]))
            self.s.append(_memmap(*p["scales"]))
            self.b.append(_memmap(*p["biases"]))
        self.sdtype = parts[0]["scales"][1]["dtype"]
        rows = np.array([w.shape[0] for w in self.w], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(rows)])
        self.total_rows = int(self.starts[-1])
        self.packed = self.w[0].shape[1]
        self.n_groups = self.s[0].shape[1]
        self.dim = None  # set from the model (head_dim)
        self.weight_scale = None if ws is None else float(ws.reshape(-1)[0])
        # Async readahead: a cold row costs 3 SSD page faults (weight, scales,
        # biases); taken one by one that is 8-23 ms per token. madvise(WILLNEED)
        # on all pages first lets the SSD serve them in parallel (~0.5 ms).
        self._mm = {}
        for arrs in (self.w, self.s, self.b):
            for a in arrs:
                if a.filename not in self._mm:
                    fd = os.open(a.filename, os.O_RDONLY)
                    self._mm[a.filename] = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
                    os.close(fd)
        self._loc = [[(a.filename, a.offset, a.strides[0]) for a in arrs] for arrs in (self.w, self.s, self.b)]
        self._lock = threading.Lock()
        self.ahead, self._ahead_pool = None, None   # (key, future) of a read started for a later pass

    def prefetch(self, shard: np.ndarray, local: np.ndarray):
        pg = mmap.PAGESIZE
        for loc in self._loc:
            for sh, r in zip(shard.tolist(), local.tolist()):
                path, off, rb = loc[sh]
                o = off + r * rb
                a = o // pg * pg
                self._mm[path].madvise(mmap.MADV_WILLNEED, a, o + rb - a)

    # A prefill chunk needs thousands of cold rows. Through the memory maps that is
    # one page fault at a time once the model's 22 GB are wired and the page cache
    # is under pressure (16384 rows: 14 s in the server, 5.7 s standalone);
    # ``pread`` from a few threads reads them in parallel (0.25 s).
    PREAD_MIN = 256
    PREAD_THREADS = 16
    PREAD_SLICES = 64   # concurrent reads of the C helper

    def _pread(self, shard: np.ndarray, local: np.ndarray, outs):
        from concurrent.futures import ThreadPoolExecutor

        with self._lock:
            if getattr(self, "_pool", None) is None:
                self._fds = {}
                for loc in self._loc:
                    for path, _, _ in loc:
                        if path not in self._fds:
                            self._fds[path] = os.open(path, os.O_RDONLY)
                # per array (weight, scales, biases), by shard: file descriptor, offset of row 0, row bytes
                self._tab = [(np.array([self._fds[l[0]] for l in loc], np.int32), np.array([l[1] for l in loc], np.int64),
                              loc[0][2]) for loc in self._loc]
                self._pool = ThreadPoolExecutor(self.PREAD_THREADS)
        # In C without the GIL when the helper builds (warm rows: 18 ms for 8192 instead
        # of 104 ms; cold rows are bound by the SSD either way, 0.13-0.19 s).
        if q4_io.lib() is not None and all(
                q4_io.pread_rows(fd[shard], off[shard] + local * rb, o, self.PREAD_SLICES)
                for (fd, off, rb), o in zip(self._tab, outs)):
            return
        M = shard.size
        views = [o.view(np.uint8).reshape(M, -1) for o in outs]
        sh_l, r_l = shard.tolist(), local.tolist()
        fds, locs = self._fds, self._loc

        def work(lo):
            for j in range(lo, min(lo + step, M)):
                sh, r = sh_l[j], r_l[j]
                for a in range(3):
                    path, off, rb = locs[a][sh]
                    views[a][j] = np.frombuffer(os.pread(fds[path], rb, off + r * rb), np.uint8)

        step = (M + self.PREAD_THREADS - 1) // self.PREAD_THREADS
        list(self._pool.map(work, range(0, M, step)))

    def setup(self, head_dim: int):
        self.dim = head_dim
        self.bits = self.packed * 32 // head_dim
        self.group_size = head_dim // self.n_groups

    def lookup(self, g: np.ndarray) -> mx.array:
        """Rows ``g`` ([M] global row ids) -> [M, head_dim] dequantized."""
        return self.finish(*self.read(g))

    def read_ahead(self, key: bytes, g: np.ndarray):
        """Start ``read(g)`` on a thread for a later pass identified by ``key``."""
        from concurrent.futures import ThreadPoolExecutor

        if self._ahead_pool is None:
            self._ahead_pool = ThreadPoolExecutor(1)
        self.ahead = (key, self._ahead_pool.submit(self.read, g))

    def take_ahead(self, key: bytes):
        """The rows read ahead for ``key`` (waits for them), or None."""
        ah, self.ahead = self.ahead, None
        return ah[1].result() if ah is not None and ah[0] == key else None

    def read(self, g: np.ndarray):
        """The packed rows ``g`` as numpy arrays (no MLX calls: safe on a thread)."""
        g = g.reshape(-1)
        shard = np.searchsorted(self.starts, g, side="right") - 1
        local = g - self.starts[shard]
        M = g.size
        w = np.empty((M, self.packed), np.uint32)
        s = np.empty((M, self.n_groups), self.s[0].dtype)
        b = np.empty((M, self.n_groups), self.b[0].dtype)
        if M > self.PREAD_MIN:
            self._pread(shard, local, (w, s, b))
        elif M <= 64:
            self.prefetch(shard, local)
            for j in range(M):
                sh, r = shard[j], local[j]
                w[j], s[j], b[j] = self.w[sh][r], self.s[sh][r], self.b[sh][r]
        else:
            self.prefetch(shard, local)
            order = np.argsort(shard, kind="stable")
            ss = shard[order]
            cuts = np.flatnonzero(np.diff(ss)) + 1
            for grp in np.split(order, cuts):
                sh = shard[grp[0]]
                r = local[grp]
                w[grp], s[grp], b[grp] = self.w[sh][r], self.s[sh][r], self.b[sh][r]
        return w, s, b

    def finish(self, w, s, b) -> mx.array:
        sc, bi = _to_mx(s, self.sdtype), _to_mx(b, self.sdtype)
        if self.weight_scale is not None:
            sc, bi = sc * self.weight_scale, bi * self.weight_scale
        return mx.dequantize(mx.array(w), sc, bi, group_size=self.group_size, bits=self.bits)


class CPUNgram(nn.Module):
    """Replaces ``NGramEmbedding``: hashes on the CPU, rows from ``NgramStore``."""

    def __init__(self, emb: L4.NGramEmbedding, store: NgramStore):
        super().__init__()
        self.n = emb.ngram_size
        self.hpn = emb.heads_per_ngram
        self.eos = emb.eos_token_id
        self.eos_token_id = emb.eos_token_id
        self.head_vocab_sizes = emb.head_vocab_sizes
        self._np_mults = np.array(emb._mults.tolist(), dtype=np.int64)
        self._np_sizes = np.array(emb._sizes.tolist(), dtype=np.int64)
        self._np_offsets = np.array(emb._offsets.tolist(), dtype=np.int64)
        self._store = store

    def _tokens(self, history: np.ndarray) -> list:
        n, eos = self.n, self.eos
        new = history.shape[1] - (n - 1)
        toks = [history[:, n - 1:], history[:, n - 2: n - 2 + new]]
        for s in range(2, n):
            older = history[:, n - 1 - s: n - 1 - s + new]
            toks.append(np.where(toks[-1] == eos, eos, older))
        return toks

    def rows(self, history: np.ndarray) -> np.ndarray:
        """Global table rows [B, S, heads] for the new tokens of ``history``."""
        toks = self._tokens(history)
        m = self._np_mults
        mixed = toks[0] * m[0]
        out = []
        for s in range(1, self.n):
            mixed = np.bitwise_xor(mixed, toks[s] * m[s])
            lo = (s - 1) * self.hpn
            out.append(mixed[..., None] % self._np_sizes[lo: lo + self.hpn])
        return np.concatenate(out, axis=-1) + self._np_offsets

    def __call__(self, ids: mx.array, cache=None) -> mx.array:
        n, eos = self.n, self.eos
        ids_np = np.array(ids).astype(np.int64)
        B, S = ids_np.shape
        if cache is not None and cache[3] is not None:
            prev = np.array(cache[3]).astype(np.int64) ^ eos
        else:
            prev = np.full((B, n - 1), eos, np.int64)
        history = np.concatenate([prev, ids_np], axis=1)
        if cache is not None:
            cache[3] = mx.array((history[:, -(n - 1):] ^ eos).astype(np.int32))
            if isinstance(cache, Q4Cache):
                cache.pend_hist = history
        got = self._store.take_ahead(history.tobytes())
        if got is not None:
            emb = self._store.finish(*got)
        else:
            emb = self._store.lookup(self.rows(history).reshape(-1))
        return emb.reshape(B, S, -1)

    def ahead(self, before, tokens):
        """Start the table read of a later pass over ``tokens`` that follows the
        tokens ``before`` (its last n - 1 matter). A prefill chunk reads 8192 rows
        from the SSD (0.15-0.19 s); started one chunk early, the GPU never waits."""
        if len(tokens) <= self._store.PREAD_MIN:
            return
        n = self.n
        prev = ([self.eos] * (n - 1) + [int(t) for t in before[-(n - 1):]])[-(n - 1):]
        history = np.array([prev + [int(t) for t in tokens]], np.int64)
        self._store.read_ahead(history.tobytes(), self.rows(history).reshape(-1))


# ------------------------------------------------------------- rollback cache
class Q4Cache(ArraysCache):
    """Rewindable cache of one gated-delta layer (size 2) or the PLE layer (4).

    Slots keep mlx-lm's meaning: 0 conv window, 1 recurrent state, 2 PLE conv
    window, 3 n-gram history (``token ^ eos``). After a pass the cache holds
    what ``commit(n_keep)`` needs to rewind into the middle of it.

    After a ``q4_fast`` pass a partial rewind is deferred (``defer``): the next
    fast pass redoes the kept tokens inside its own kernels instead of paying
    for a separate replay of every layer's state. Reading slot 0 / 1 or
    ``state`` any other way materializes it first.
    """

    def __init__(self, size: int, eos: int = 0):
        super().__init__(size=size)
        self.eos = eos
        self.pend = None
        self.pend_ple = None
        self.pend_hist = None
        self.defer = None

    def _rewind(self, p: dict, n_keep: int):
        T = p["T"]
        conv_input = p.get("conv_input")
        if conv_input is None:  # q4_fast keeps the old window and the new projections
            conv_input = mx.concatenate([p["conv_state"], p["qkv"][None]], axis=1)
        n_conv = conv_input.shape[1] - T
        self.cache[0] = mx.contiguous(conv_input[:, n_keep: n_keep + n_conv, :])
        if n_keep == 0:
            self.cache[1] = p["state0"]
        else:
            r = {k: p[k][:, :n_keep] for k in ("q", "k", "v", "g", "beta")}
            _, self.cache[1] = _recurrence(**r, state=p["state0"])

    def materialize(self):
        if self.defer is not None:
            (p, n_keep), self.defer = self.defer, None
            self._rewind(p, n_keep)

    def __getitem__(self, idx):
        if self.defer is not None and idx in (0, 1):
            self.materialize()
        return self.cache[idx]

    @property
    def state(self):
        self.materialize()
        return self.cache, self.left_padding, self.lengths

    @state.setter
    def state(self, v):
        self.defer = None
        self.cache, self.left_padding, self.lengths = v

    def commit(self, n_keep: int):
        p, self.pend = self.pend, None
        if p is not None and n_keep != p["T"]:
            if "qkv" in p and n_keep > 0:
                self.defer = (p, n_keep)
            else:
                self._rewind(p, n_keep)
        full, self.pend_ple = self.pend_ple, None
        hist, self.pend_hist = self.pend_hist, None
        if hist is not None:  # PLE layer: hist = 2 previous tokens + the T new ones
            T = hist.shape[1] - 2
            if n_keep != T:
                self[3] = mx.array((hist[:, n_keep: n_keep + 2] ^ self.eos).astype(np.int32))
                n_state = full.shape[1] - T
                self[2] = mx.contiguous(full[:, n_keep: n_keep + n_state])


def _recurrence(q, k, v, g, beta, state):
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        return gated_delta_kernel(q, k, v, g, beta, state)
    return gated_delta_ops(q, k, v, g, beta, state)


class RollbackGDN4(nn.Module):
    """``qwen4_exp.GatedDeltaNet`` that records rollback info in a ``Q4Cache``."""

    def __init__(self, gdn: L4.GatedDeltaNet):
        super().__init__()
        self.gdn = gdn

    def __call__(self, x, mask=None, cache=None):
        if not isinstance(cache, Q4Cache):
            return self.gdn(x, mask, cache)
        L = self.gdn
        B, S, _ = x.shape
        qkv = L.in_proj_qkv(x)
        z = L.in_proj_z(x).reshape(B, S, L.n_v, L.dv)
        b = L.in_proj_b(x)
        a = L.in_proj_a(x)
        conv_state = cache[0]
        if conv_state is None:
            conv_state = mx.zeros((B, L.conv_kernel_size - 1, L.conv_dim), x.dtype)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        conv_out = nn.silu(L.conv1d(conv_input))
        q, k, v = mx.split(conv_out, [L.key_dim, 2 * L.key_dim], axis=-1)
        q = q.reshape(B, S, L.n_k, L.dk)
        k = k.reshape(B, S, L.n_k, L.dk)
        v = v.reshape(B, S, L.n_v, L.dv)
        q, k = normalize_qk(q, k, inv_scale=L.dk ** -0.5, eps=1e-6)
        beta = mx.sigmoid(b)
        g = compute_g(L.A_log, a, L.dt_bias)
        state0 = cache[1]
        if state0 is None:
            state0 = mx.zeros((B, L.n_v, L.dv, L.dk), mx.float32)
        out, state = _recurrence(q, k, v, g, beta, state0)
        n_conv = L.conv_kernel_size - 1
        cache[0] = mx.contiguous(conv_input[:, -n_conv:, :])
        cache[1] = state
        cache.pend = dict(T=S, conv_input=conv_input, state0=state0, q=q, k=k, v=v, g=g, beta=beta)
        return L.out_proj(L.norm(out, gate=z).reshape(B, S, -1))


def _ple_short_conv(ple: L4.PLELayer):
    """PLE conv that also records its window input for rollback."""

    def short_conv(x, cache):
        n = ple.short_conv_state_len
        state = cache[2] if (cache is not None and cache[2] is not None) else \
            mx.zeros((x.shape[0], n, x.shape[-1]), dtype=x.dtype)
        full = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache[2] = mx.contiguous(full[:, -n:])
            if isinstance(cache, Q4Cache):
                cache.pend_ple = full
        return nn.silu(ple.conv1d(full))

    return short_conv


# ----------------------------------------------------------------- loading
def _fold_marker():
    # sanitize() decides whether norms are stored as w (for 1 + w) from the
    # n-gram shard names; we drop those keys, so keep a marker that says so.
    return "language_model.zz" + NGRAM_KEY + "shards.marker"


def load(path: str | Path, offload_ngram: bool = True):
    """Load model (and the n-gram store) from an MLX Qwen4 checkpoint dir."""
    path = Path(path)
    config = load_config(path)
    model_class, args_class = _get_classes(config)
    args = args_class.from_dict(config)
    model = model_class(args)

    files = sorted(glob.glob(str(path / "model*.safetensors")))
    weights = {}
    for f in files:
        weights.update(mx.load(f))
    raw_mtp = {k: v for k, v in weights.items() if k.startswith("mtp.")}
    ngram_prefix = None
    if offload_ngram:
        drop = [k for k in weights if NGRAM_KEY in k]
        ngram_prefix = drop[0][: drop[0].index(NGRAM_KEY) + len(NGRAM_KEY)]
        for k in drop:
            del weights[k]
        weights[_fold_marker()] = mx.zeros((1,))
    weights = {k: v for k, v in weights.items() if not k.startswith(("vision_tower.", "model.visual."))}
    weights = model.sanitize(weights)
    weights.pop("zz" + NGRAM_KEY + "shards.marker", None)
    for k in [k for k in weights if k.startswith("zz.")]:
        del weights[k]

    store = None
    if offload_ngram:
        for layer in model.model.layers:
            if layer.ple is not None:
                emb = layer.ple.ple_embedding
                store = NgramStore(path, ngram_prefix)
                store.setup(emb.ngram_embedding[0].weight.shape[1])
                layer.ple.ple_embedding = CPUNgram(emb, store)

    qcfg = config.get("quantization", {})

    def pred(p, m):
        if not hasattr(m, "to_quantized") or f"{p}.scales" not in weights:
            return False
        return infer_quant_config(p, m, weights)

    nn.quantize(model, group_size=qcfg.get("group_size", 64), bits=qcfg.get("bits", 4),
                mode=qcfg.get("mode", "affine"), class_predicate=pred)
    model.load_weights(list(weights.items()), strict=True)
    # Inference mode: in training mode (the nn.Module default) the attention layers
    # skip their sparse prefill kernel and attend over the whole context with a mask
    # (10 -> 90 ms per layer for a 512-token chunk at 29k tokens).
    model.eval()
    mx.eval(model.parameters())
    # Keep the weights resident: unwired, macOS compresses/swaps them between
    # passes and every step pays for it (mlx-lm's generate does the same).
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    return model, config, store, raw_mtp


# ------------------------------------------------------------ requantization
# The checkpoint gives 8 bits to every matrix outside the experts. They are a
# small part of the file but 65% of the bytes read per token (1.86 of 2.85 GB:
# gated-delta projections 1.07 GB, mixers 0.36, attention 0.30, shared expert
# 0.13), and decoding is memory-bound. ``requantize`` rewrites chosen groups at
# fewer bits in memory (from the 8-bit values; a few seconds at load).
DENSE_GROUPS = ("gdn", "hc", "att", "shared", "head")


def dense_modules(model, group: str, head=None) -> list:
    """The quantized linears of one group (plus the MTP head's, when given)."""
    out = []
    layers = list(model.model.layers) + (list(head.layers) if head is not None else [])
    for layer in layers:
        if group == "gdn" and layer.layer_type == "linear_attention":
            g = layer.linear_attn
            g = getattr(g, "gdn", g)
            out += [g.in_proj_qkv, g.in_proj_z, g.out_proj]
        if group == "att" and layer.layer_type != "linear_attention":
            a = layer.self_attn
            out += [a.q_proj, a.k_proj, a.v_proj, a.o_proj, a.indexer.index_qk_proj]
        if group == "hc":
            for h in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
                out += [h.input_mix_weight_down, h.input_mix_weight_up]
        if group == "shared":
            se = layer.mlp.shared_expert
            out += [se.gate_proj, se.up_proj, se.down_proj]
    if group == "hc":
        for m in [model.model] + ([head] if head is not None else []):
            out += [m.hyper_connection_mixer.input_mix_weight_down, m.hyper_connection_mixer.input_mix_weight_up]
    if group == "head":
        out = [model.lm_head]
    return out


def parse_dense(spec: str) -> dict:
    """``"gdn=5,hc=5:32,att=6"`` -> {group: (bits, group_size)}; ``"all=5"`` sets
    every group but the head."""
    out = {}
    for part in filter(None, (spec or "").split(",")):
        name, val = part.split("=")
        bits, _, gs = val.partition(":")
        fmt = (int(bits), int(gs or 64))
        for g in (DENSE_GROUPS[:-1] if name == "all" else (name,)):
            if g not in DENSE_GROUPS:
                raise ValueError(f"unknown group {g!r}; one of {DENSE_GROUPS} or all")
            out[g] = fmt
    return out


def requantize(model, spec, head=None) -> float:
    """Requantize groups of dense matrices in place. ``spec``: a ``parse_dense``
    string or dict. Call before ``compile_layers`` / ``q4_fast.install`` (they
    capture the arrays). Returns the bytes saved per decoded token."""
    spec = parse_dense(spec) if isinstance(spec, str) else spec
    saved = 0
    for group, (bits, gs) in spec.items():
        for m in dense_modules(model, group, head):
            if (m.bits, m.group_size) == (bits, gs):
                continue
            before = m.weight.nbytes + 2 * m.scales.nbytes
            w = mx.dequantize(m.weight, m.scales.astype(mx.float32), m.biases.astype(mx.float32),
                              group_size=m.group_size, bits=m.bits)
            q, sc, bi = mx.quantize(w, gs, bits)
            m.weight, m.scales, m.biases = q, sc.astype(mx.bfloat16), bi.astype(mx.bfloat16)
            m.bits, m.group_size = bits, gs
            mx.eval(m.weight, m.scales, m.biases)
            saved += before - (m.weight.nbytes + 2 * m.scales.nbytes)
    mx.clear_cache()
    return saved


# ------------------------------------------------------------ spec wrapper
KV_STEP = 4096


def attention_cache() -> CacheList:
    """(keys / values, indexer keys) of one attention layer. The buffers grow
    ``KV_STEP`` tokens at a time: every growth copies them whole, and at mlx-lm's
    256 that is 1.7 GB of copies per 256 tokens once the context is 64k."""
    kv, idx = KVCache(), KVCache()
    kv.step = idx.step = KV_STEP
    return CacheList(kv, idx)


class Q4Spec:
    def __init__(self, model):
        self.model = model
        self.lm = model
        self.inner = model.model
        self.args = model.args.text
        model.eval()  # see ``load``: training mode turns the sparse prefill kernel off
        self.hc = self.args.hc_count
        for layer in self.inner.layers:
            if layer.layer_type == "linear_attention" and not isinstance(layer.linear_attn, RollbackGDN4):
                layer.linear_attn = RollbackGDN4(layer.linear_attn)
            if layer.ple is not None:
                layer.ple._short_conv = _ple_short_conv(layer.ple)
        self.fa_idx = self.inner.first_attention
        eos = self.args.eos_token_id
        self.eos = eos[0] if isinstance(eos, list) else eos

    def make_cache(self, rollback=None) -> List:
        caches = []
        for layer in self.inner.layers:
            if layer.layer_type == "full_attention":
                caches.append(attention_cache())
            else:
                caches.append(Q4Cache(2 if layer.ple is None else 4, eos=self.eos))
        return caches

    def forward(self, tokens: mx.array, cache: List, last_logits_only: bool = False) -> ForwardOutput:
        """``last_logits_only``: the output head only on the last row (a prefill
        chunk needs no other; 1024 rows of it cost 0.23 s). ``logits`` then has one row."""
        if getattr(self, "_fast", None) is not None and tokens.size <= q4_fast.MAX_T:
            return q4_fast.fast_forward(self, tokens, cache)
        if getattr(self, "_compiled", None) is not None:
            return compiled_forward(self, tokens, cache, last_logits_only)
        tokens = tokens.astype(mx.uint32)
        ids = tokens.astype(mx.int32)[None]
        h = self.inner.embed_tokens(ids)
        mask = create_attention_mask(h, cache=cache[self.fa_idx][0])
        h = mx.tile(h, (1, 1, self.hc))
        for layer, c in zip(self.inner.layers, cache):
            h = layer(h, mask=mask, conv_mask=None, cache=c, ids=ids)
        sample = self.inner.hyper_connection_mixer(h)
        logits = self.lm.lm_head(sample[:, -1:] if last_logits_only else sample)
        return ForwardOutput(tokens, logits[0], h[0], sample[0])

    def ahead(self, before, tokens) -> None:
        """Start the n-gram table read of a later pass over ``tokens`` (token ids;
        ``before``: the tokens in front of it) in the background."""
        for layer in self.inner.layers:
            if layer.ple is not None and isinstance(layer.ple.ple_embedding, CPUNgram):
                layer.ple.ple_embedding.ahead(before, tokens)

    def prefill(self, tokens: mx.array, cache: List, step: int = 2048, before=()) -> ForwardOutput:
        """``before``: the last tokens already in ``cache`` (only for the read-ahead)."""
        outs = []
        toks = list(before[-4:]) + tokens.tolist()
        nb = len(toks) - tokens.size
        for s in range(0, tokens.size, step):
            nxt = nb + s + step
            if nxt < len(toks):
                self.ahead(toks[max(0, nxt - 4): nxt], toks[nxt: nxt + step])
            out = self.forward(tokens[s: s + step], cache)
            self.commit(cache, out.tokens.size)
            mx.eval(out.logits, out.hidden, out.normed, [c.state for c in cache])
            outs.append(out)
        if len(outs) == 1:
            return outs[0]
        cat = lambda xs: mx.concatenate(xs, axis=0)
        return ForwardOutput(cat([o.tokens for o in outs]), outs[-1].logits,
                             cat([o.hidden for o in outs]), cat([o.normed for o in outs]))

    def commit(self, cache: List, n_keep: int, last=None):
        T = None
        for c in cache:
            if isinstance(c, Q4Cache) and c.pend is not None:
                T = c.pend["T"]
                break
        for c in cache:
            if isinstance(c, Q4Cache):
                c.commit(n_keep)
            elif T is not None and T > n_keep:
                c.trim(T - n_keep)
        return None


# ------------------------------------------------------------------- MTP
class Q4MTPHead(nn.Module):
    """e = fc_embedding(norm_e(embed(x_{i+1}))); h = fc_hidden(norm_h(H_i)) per
    stream, + e on every stream; one full-attention decoder layer; the mixer
    gives the single stream for lm_head, the multi stream feeds the next step."""

    def __init__(self, args, hidden_norm_dim: int):
        super().__init__()
        d, self.hc, self.d = args.hidden_size, args.hc_count, args.hidden_size
        self.pre_fc_norm_embedding = L4.RMSNorm(d, eps=args.rms_norm_eps)
        self.hn_dim = hidden_norm_dim
        # per-stream norm over the hc streams (vLLM fused_pre_fc_norms_split); measured
        # teacher-forced top-1 0.725 vs 0.709 for one norm over all hc * d
        self.pre_fc_norm_hidden = L4.RMSNorm(hidden_norm_dim, eps=args.rms_norm_eps,
                                             group_size=d if hidden_norm_dim != d else None)
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        self.layers = [L4.DecoderLayer(args, layer_idx=args.layer_types.index("full_attention"))]
        assert self.layers[0].ple is None
        self.hyper_connection_mixer = L4.GatedResidual(args, use_combine=False)

    def _embed(self, emb, hidden):
        B, T, _ = hidden.shape
        e = self.fc_embedding(self.pre_fc_norm_embedding(emb))
        if self.hn_dim == self.d:  # one weight shared by the streams
            h = self.pre_fc_norm_hidden(hidden.reshape(B, T, self.hc, self.d))
        else:
            h = self.pre_fc_norm_hidden(hidden).reshape(B, T, self.hc, self.d)
        h = self.fc_hidden(h) + e[..., None, :]
        return h.reshape(B, T, self.hc * self.d)

    def install_fast(self):
        """Mixers and MoE of the head on the ``q4_kernels`` (short passes only)."""
        self._fast = (q4_fast._Att(self.layers[0]), q4_fast._HC(self.hyper_connection_mixer),
                      mx.compile(self._embed))
        mixer = self._fast[1]
        self._fast_mix = mx.compile(lambda h: mixer(h)[0])

    def __call__(self, emb, hidden, cache):
        B, T, _ = hidden.shape
        fast = getattr(self, "_fast", None)
        if fast is not None and B == 1 and T <= q4_fast.MAX_T:
            att = fast[0]
            h = fast[2](emb, hidden)
            mask = create_attention_mask(h, cache=cache[0])
            multi = att(h.reshape(T, -1), mask, cache)
            return self._fast_mix(multi)[None], multi[None]
        h = self._embed(emb, hidden)
        mask = create_attention_mask(h, cache=cache[0])
        multi = self.layers[0](h, mask=mask, conv_mask=None, cache=cache, ids=None)
        return self.hyper_connection_mixer(multi), multi

    def step_at(self, emb, hidden, cache, pos, n_visible, tail: int):
        """One chained draft step whose place in the sequence is only known on
        the GPU: position ``pos`` (int array), attending to the cache rows
        ``< n_visible`` (int array) and ``>= tail`` (earlier chained steps and
        itself). The row is appended at the end of the cache and dropped later
        with everything from ``n_visible`` on. Kernel path only."""
        att, embed = self._fast[0], self._fast[2]
        h = embed(emb, hidden).reshape(1, -1)
        j = mx.arange(cache[0].offset + 1)
        mask = (j < n_visible) | (j >= tail)
        multi = att(h, mask, cache, off=pos.astype(mx.uint32).reshape(1))
        return self._fast_mix(multi)[None], multi[None]


# A fine-tuned head: a safetensors file of replacement ``mtp.*`` tensors with the
# checkpoint's names, shapes and quantization (``scripts/q4_fetch_head.py`` gets
# the chain-tuned one of zjj1993/Qwen4-35B-A3B-oQ4e-mtp-ChainTuned: second draft
# right 72% of the time instead of 50%, notes/qwen4.md).
TUNED_HEAD = Path(__file__).resolve().parent.parent / "models" / "mtp-heads" / "qwen4-chaintuned-v3.safetensors"


def load_mtp_head(spec: Q4Spec, raw: dict, fold: bool = True, tuned="auto") -> Q4MTPHead:
    """``tuned``: a file of replacement head tensors; "auto": ``TUNED_HEAD`` when it
    exists; None / "" / "stock": the checkpoint's own head. The file used (or
    None) is left in ``head.tuned``."""
    tuned = (TUNED_HEAD if TUNED_HEAD.exists() else None) if tuned == "auto" else (tuned if tuned not in ("", "stock") else None)
    if tuned:
        new = mx.load(str(tuned))
        bad = [k for k, v in new.items() if k not in raw or raw[k].shape != v.shape or raw[k].dtype != v.dtype]
        if bad:
            raise ValueError(f"{tuned}: {len(bad)} tensors do not match the checkpoint's MTP head, e.g. {bad[0]}")
        raw = {**raw, **new}
    w = {k[len("mtp."):]: v for k, v in raw.items()}
    # same transforms as the main model's sanitize for these names
    for p in [k[: -len(".block_inject_weight.weight")] for k in w if k.endswith("block_inject_weight.weight")]:
        C4._merge_linears(w, [p + ".input_mix_weight_down", p + ".block_inject_weight"],
                          target=p + ".input_mix_weight_down")
    for k in list(w):
        if k.endswith("conv1d.weight") and w[k].ndim == 3 and w[k].shape[1] == 1:
            w[k] = w[k].transpose(0, 2, 1)
    norms = [k for k in w if k.endswith(C4._FOLD_ONE) or k.startswith("pre_fc_norm")]
    # Norms are stored zero-centred (1 + w), like the main model's in this layout
    # (fold=False gives 0% draft accuracy).
    if fold:
        for k in norms:
            w[k] = 1.0 + w[k]
    head = Q4MTPHead(spec.args, w["pre_fc_norm_hidden.weight"].shape[0])

    def pred(p, m):
        if not hasattr(m, "to_quantized") or f"{p}.scales" not in w:
            return False
        return infer_quant_config(p, m, w)

    nn.quantize(head, class_predicate=pred)
    head.load_weights(list(w.items()), strict=True)
    head.eval()
    mx.eval(head.parameters())
    head.folded = fold
    head.tuned = str(tuned) if tuned else None
    return head


EMPTY = mx.array([], dtype=mx.uint32)


class Q4MTPDrafter:
    """Same protocol as ``mtp.MTPDrafter`` (see its docstring); the hidden is
    the target's multi-stream state and chained steps feed the head's own
    multi stream."""

    def __init__(self, spec: Q4Spec, head: Q4MTPHead, name: str = "mtp", vocab: Optional[mx.array] = None,
                 conf: float = 0.0):
        """``conf > 0``: draft up to ``k`` tokens but stop as soon as the product of
        the head's top-1 probabilities so far drops below ``conf`` (the first draft
        is always kept). Each extra draft costs a verify row (~4-5 ms of expert
        reads), so drafts that are unlikely to be accepted are not worth sending."""
        self.spec, self.head, self.name = spec, head, name
        self.conf = conf
        self.conf_log = []  # (step, top-1 prob) of the last draft call, for calibration
        self.embed = spec.inner.embed_tokens
        self.vocab = vocab
        self.sub_head = None
        if vocab is not None:
            lm = spec.lm.lm_head
            sub = nn.QuantizedLinear(lm.weight.shape[1] * 32 // lm.bits, vocab.size, bias=False,
                                     group_size=lm.group_size, bits=lm.bits)
            sub.weight, sub.scales, sub.biases = lm.weight[vocab], lm.scales[vocab], lm.biases[vocab]
            mx.eval(sub.parameters())
            self.sub_head = sub

    def _logits(self, g):
        return self.sub_head(g) if self.sub_head is not None else self.spec.lm.lm_head(g)

    def _argmax(self, logits):
        t = mx.argmax(logits, axis=-1).astype(mx.uint32)
        return self.vocab[t] if self.vocab is not None else t

    def make_cache(self):
        return attention_cache()

    def start(self, prompt: List[int], prefill: ForwardOutput):
        hs = prefill.hidden
        self.cache = self.make_cache()
        self.n_chain = 0
        self.consumed = False
        self.pend_h, self.pend_tok = hs, list(prompt[1:])
        if len(prompt) > 1:
            self.head(self.embed(mx.array(prompt[1:], mx.int32)[None]), hs[None, :-1], self.cache)
            mx.eval(self.cache.state)
            self.pend_h, self.pend_tok = hs[-1:], []

    def draft(self, last: int, k: int, first=None) -> mx.array:
        """``first`` (confidence-gated mode): called with the first draft and the
        head's probability for it; a list it returns is sent as the round's
        drafts instead of the head's further ones (``self.alt`` tells)."""
        self.n_chain = 0
        self.alt = False
        if k <= 0:
            self.consumed = False
            return EMPTY
        self.consumed = True
        toks = mx.array(self.pend_tok + [last], mx.int32)
        g, multi = self.head(self.embed(toks[None]), self.pend_h[None], self.cache)
        g, multi = g[:, -1:], multi[:, -1:]
        out = []
        if self.conf <= 0:
            for i in range(k):
                d = self._argmax(self._logits(g)[0])
                out.append(d)
                if i + 1 < k:
                    g, multi = self.head(self.embed(d[None].astype(mx.int32)), multi, self.cache)
                    self.n_chain += 1
            return mx.concatenate(out)
        # confidence-gated: one sync per draft step
        self.conf_log = []
        cum = 1.0
        for i in range(k):
            lg = self._logits(g)[0].astype(mx.float32)
            d = self._argmax(lg)
            p = mx.exp(mx.max(lg, axis=-1) - mx.logsumexp(lg, axis=-1))
            if i == 0 and first is not None:
                mx.eval(d, p)
                alt = first(d.item(), p.item())
                if alt:
                    self.alt = True
                    self.conf_log = [p.item()]
                    return mx.array(alt, mx.uint32)
            if i + 1 < k:  # start the next step now; it is dropped if we stop here
                g, multi = self.head(self.embed(d[None].astype(mx.int32)), multi, self.cache)
                mx.async_eval(g, multi)
            cum *= p.item()
            self.conf_log.append(cum)
            if i > 0 and cum < self.conf:
                if i + 1 < k:
                    self.cache.trim(1)  # the speculative next step
                break
            out.append(d)
            if i + 1 < k:
                self.n_chain += 1
        return mx.concatenate(out)

    def commit(self, out: ForwardOutput, n_accepted: int):
        n = n_accepted
        if self.n_chain:
            self.cache.trim(self.n_chain)
        self.n_chain = 0
        h = out.hidden[: n + 1]
        toks = out.tokens[: n + 1].tolist()
        if self.consumed:
            self.pend_h, self.pend_tok = h, toks[1:]
        else:
            self.pend_h = mx.concatenate([self.pend_h, h])
            self.pend_tok = self.pend_tok + toks
        self.consumed = False


class Q4FusedMTP:
    """MTP drafts computed inside the verify pass's graph (greedy decoding).

    The classic loop syncs three times per round (two draft steps, the verify)
    and the GPU idles while Python reads each result. Here the verify graph
    continues on the GPU: the accepted count ``n`` is computed there, the head
    runs over all T rows with the target's own tokens (rows after ``n`` are
    garbage, later rows cannot affect earlier ones, and they are trimmed), row
    ``n`` gives the first draft, and the chained steps take their position and
    visible context from ``n`` (``Q4MTPHead.step_at``). One sync per round.
    """

    def __init__(self, spec: Q4Spec, head: Q4MTPHead, vocab: Optional[mx.array] = None, name: str = "fmtp"):
        if getattr(head, "_fast", None) is None or not head._fast[0].fused:
            raise ValueError("Q4FusedMTP needs head.install_fast() with the fused attention path")
        self.d = Q4MTPDrafter(spec, head, name=name, vocab=vocab)  # for the trimmed head and the prompt pass
        self.spec, self.head, self.name = spec, head, name
        self.embed = spec.inner.embed_tokens

    def room(self, n_tokens: int) -> bool:
        """Whether a context of ``n_tokens`` stays on the head's fused attention path."""
        return n_tokens + 2 * q4_fast.MAX_T <= self.head.layers[0].self_attn.indexer.token_budget

    def start(self, prompt: List[int], prefill: ForwardOutput):
        hs = prefill.hidden
        self.cache = self.d.make_cache()
        if len(prompt) > 1:
            self.head(self.embed(mx.array(prompt[1:], mx.int32)[None]), hs[None, :-1], self.cache)
            mx.eval(self.cache.state)

    def attach(self, hidden: mx.array, target: mx.array, n: mx.array, k: int):
        """Lazy drafts for the next round. ``hidden`` [T, hc * d] and ``target`` [T]
        of a pass, ``n`` (int array) the row whose target token comes next.
        Returns ``(drafts [k] uint32, cum [k] f32)``: cum[i] is the product of
        the head's top-1 probabilities of drafts 0..i."""
        T = hidden.shape[0]
        base = self.cache[0].offset
        g, multi = self.head(self.embed(target.astype(mx.int32)[None]), hidden[None], self.cache)
        g, multi = mx.take(g[0], n, axis=0)[None, None], mx.take(multi[0], n, axis=0)[None, None]
        drafts, cums, cum = [], [], None
        for i in range(k):
            lg = self.d._logits(g)[0].astype(mx.float32)
            d = self.d._argmax(lg)
            p = mx.exp(mx.max(lg, axis=-1) - mx.logsumexp(lg, axis=-1))
            cum = p if cum is None else cum * p
            drafts.append(d)
            cums.append(cum)
            if i + 1 < k:
                g, multi = self.head.step_at(self.embed(d[None].astype(mx.int32)), multi, self.cache,
                                             pos=base + n + 1 + i, n_visible=base + n + 1, tail=base + T)
        self._drop = (T, k)
        return mx.concatenate(drafts), mx.concatenate(cums)

    def finish(self, n: int):
        """Keep the head's rows up to ``n``; drop the others and the chained steps."""
        T, k = self._drop
        self.cache.trim(T - (n + 1) + (k - 1))


def fused_generate(spec: Q4Spec, drafter: Q4FusedMTP, prompt: List[int], k: int = 2, max_tokens: int = 256,
                   eos=(), conf: float = 0.35, round_log: Optional[list] = None, lookup: bool = False,
                   row_cost: float = 0.22):
    """Greedy speculative decoding with one sync per round (see ``Q4FusedMTP``).
    Same acceptance rule and output as ``decode.speculative_generate`` with a
    ``Q4MTPDrafter(conf=conf)``: up to ``k`` drafts, the i-th (i > 0) only while
    the cumulative draft confidence is >= ``conf``. ``round_log`` collects
    (drafts sent, drafts accepted, seconds) per round.

    ``lookup=True`` adds prompt lookup on top: when the tokens that followed the
    last occurrence of the current 3-8 token suffix start with the head's own
    first draft, up to 5 of them are sent instead, as deep as pays off. A verify
    row costs ``row_cost`` of a pass (expert reads), and the acceptance of
    lookup drafts by depth is tracked while generating, so text that copies
    from its context (edits, summaries) gets long accepted runs and other text
    keeps the MTP drafts."""
    import time

    from .decode import GenResult, _finish

    cache = spec.make_cache()
    mx.synchronize()
    t0 = time.perf_counter()
    pre = spec.prefill(mx.array(prompt, mx.uint32), cache)
    last = mx.argmax(pre.logits[-1], axis=-1).item()
    drafter.start(prompt, pre)
    t1 = time.perf_counter()
    res = GenResult([last], len(prompt), t1 - t0, 0.0)
    done = last in eos or max_tokens <= 1

    from .drafters import NgramDrafter

    ng = NgramDrafter(n_max=8, n_min=3)
    q_lk = [0.9, 0.75, 0.75, 0.75, 0.75]  # P(lookup draft i accepted | the ones before were), running estimate
    res.lookup_rounds = 0

    def pick(d, cum, room):
        """The next round's drafts and whether they are lookup drafts."""
        d, cum = d.tolist(), cum.tolist()
        keep = 1
        while keep < len(d) and cum[keep] >= conf:
            keep += 1
        mtp = d[: max(0, min(keep, room))]
        if not lookup or not mtp:
            return mtp, False
        cont = ng.lookup(np.array(prompt + res.tokens, dtype=np.uint32), min(room, q4_fast.MAX_T - 1)).tolist()
        if len(cont) < 2 or cont[0] != mtp[0]:
            return mtp, False
        # expected tokens per unit of time of each plan
        best_j, best_v = 0, (1.0 + sum(cum[: len(mtp)])) / (1.0 + row_cost * len(mtp))
        e = p = 1.0
        for j in range(1, len(cont) + 1):
            p *= q_lk[j - 1]
            e += p
            if e / (1.0 + row_cost * j) > best_v:
                best_j, best_v = j, e / (1.0 + row_cost * j)
        return (cont[:best_j], True) if best_j else (mtp, False)

    if not done:
        # drafts after the prompt: the head's row for (last hidden, first token), n = 0
        d, cum = drafter.attach(pre.hidden[-1:], mx.array([last], mx.uint32), mx.array(0), k)
        mx.eval(d, cum)
        drafter.finish(0)
        drafts, from_lookup = pick(d, cum, max_tokens - 2)
    while not done:
        tic = time.perf_counter()
        nd = len(drafts)
        out = spec.forward(mx.array([last] + drafts, mx.uint32), cache)
        target = mx.argmax(out.logits, axis=-1).astype(mx.uint32)
        if nd:
            match = target[:nd] == mx.array(drafts, mx.uint32)
            n_arr = mx.cumprod(match.astype(mx.int32)).sum()
        else:
            n_arr = mx.array(0)
        d, cum = drafter.attach(out.hidden, target, n_arr, k)
        mx.eval(target, n_arr, d, cum)
        n = n_arr.item()
        nxt = target[n].item()
        spec.commit(cache, n + 1, out)
        drafter.finish(n)
        res.rounds += 1
        res.draft_n += nd
        res.draft_accepted += n
        if nd:
            res.accept_hist += [0] * (n + 1 - len(res.accept_hist))
            res.accept_hist[n] += 1
        if nd and from_lookup:
            res.lookup_rounds += 1
            for i in range(min(n + 1, nd)):
                q_lk[i] = 0.8 * q_lk[i] + 0.2 * (1.0 if i < n else 0.0)
        res.tokens, done = _finish(res.tokens + drafts[:n] + [nxt], eos, max_tokens)
        last = nxt
        drafts, from_lookup = pick(d, cum, max_tokens - len(res.tokens) - 1)
        if round_log is not None:
            round_log.append((nd, n, time.perf_counter() - tic))
    res.gen_s = time.perf_counter() - t1
    return res


class Q4LookupMTP:
    """Prompt lookup when it has been paying off, the MTP head otherwise.

    A lookup draft copies up to ``k_lookup`` tokens that followed the most
    recent earlier occurrence of the last ``n_min..n_max`` tokens. On text that
    copies from the context (code edits, summaries) it is accepted ~3 tokens
    deep, far beyond the MTP head (81% / 46% / 16% for drafts 1 / 2 / 3); on
    other text it is worse than MTP and every wasted draft costs a verify row.
    So the running mean of how many lookup tokens would have been accepted
    (scored every round against the tokens that were actually emitted) decides:
    lookup when it is at least ``min_len``, else ``k_mtp`` MTP drafts.
    """

    def __init__(self, mtp: "Q4MTPDrafter", n_min: int = 3, n_max: int = 8, k_lookup: int = 5, k_mtp: int = 2,
                 min_len: float = 1.9):
        from .drafters import NgramDrafter

        self.ng, self.mtp = NgramDrafter(n_max, n_min), mtp
        self.k_lookup, self.k_mtp, self.min_len = k_lookup, k_mtp, min_len
        self.name = f"lookup{n_min}-{n_max}+{mtp.name}"

    def start(self, prompt, prefill):
        self.ng.start(prompt, prefill)
        self.mtp.start(prompt, prefill)
        self.ema, self.prev, self.lookup_rounds = 2.5, None, 0

    def _score(self, last: int):
        """Update the running accepted length with the previous round's proposal."""
        if self.prev is None:
            return
        prop, known = self.prev
        known = known + [last]  # accepted drafts, then the target's own next token
        m = 0
        while m < len(prop) and m < len(known) and prop[m] == known[m]:
            m += 1
        est = max(self.ema, m) if m == len(known) and len(prop) > m else m  # all we could check matched
        self.ema = 0.7 * self.ema + 0.3 * est

    def draft(self, last, k):
        self._score(last)
        prop = np.array(self.ng.draft(last, min(k, self.k_lookup))).tolist() if k > 0 else []
        self.prop = prop if len(prop) >= 2 else None
        self.used = self.prop is not None and self.ema >= self.min_len
        if self.used:
            self.lookup_rounds += 1
            return mx.array(prop, mx.uint32)
        return self.mtp.draft(last, min(k, self.k_mtp))

    def commit(self, out, n_accepted):
        self.prev = (self.prop, out.tokens[1: n_accepted + 1].tolist()) if self.prop is not None else None
        self.ng.commit(out, n_accepted)
        self.mtp.commit(out, n_accepted)


# ------------------------------------------------------------- compilation
def _gdn_core(L: L4.GatedDeltaNet, x, conv_state, state0):
    """Pure gated-delta layer: returns the output and everything rollback needs."""
    B, S, _ = x.shape
    qkv = L.in_proj_qkv(x)
    z = L.in_proj_z(x).reshape(B, S, L.n_v, L.dv)
    b = L.in_proj_b(x)
    a = L.in_proj_a(x)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    conv_out = nn.silu(L.conv1d(conv_input))
    q, k, v = mx.split(conv_out, [L.key_dim, 2 * L.key_dim], axis=-1)
    q = q.reshape(B, S, L.n_k, L.dk)
    k = k.reshape(B, S, L.n_k, L.dk)
    v = v.reshape(B, S, L.n_v, L.dv)
    q, k = normalize_qk(q, k, inv_scale=L.dk ** -0.5, eps=1e-6)
    beta = mx.sigmoid(b)
    g = compute_g(L.A_log, a, L.dt_bias)
    out, state = _recurrence(q, k, v, g, beta, state0)
    out = L.out_proj(L.norm(out, gate=z).reshape(B, S, -1))
    return out, conv_input, state, q, k, v, g, beta


def compile_layers(spec: "Q4Spec"):
    """Per-layer ``mx.compile`` of everything that doesn't touch a KV cache:
    the gated-delta layers whole (with their MoE and hyper-connection mixes),
    and the mixes + MoE half of the attention layers. Fuses the many small
    elementwise ops and cuts Python graph building."""
    fns = []
    for layer in spec.inner.layers:
        if layer.layer_type == "linear_attention":
            gdn = layer.linear_attn.gdn if isinstance(layer.linear_attn, RollbackGDN4) else layer.linear_attn

            def f(h, conv_state, state0, layer=layer, gdn=gdn):
                x, inject = layer.attn_hyper_connection(h)
                out, conv_input, state, q, k, v, g, beta = _gdn_core(gdn, x, conv_state, state0)
                h = L4._inject(h, out, inject)
                x, inject = layer.mlp_hyper_connection(h)
                h = L4._inject(h, layer.mlp(x), inject)
                return h, conv_input, state, q, k, v, g, beta

            fns.append(("lin", mx.compile(f)))
        else:
            def pre(h, layer=layer):
                return layer.attn_hyper_connection(h)

            def post(h, x, inject, layer=layer):
                h = L4._inject(h, x, inject)
                x, inject = layer.mlp_hyper_connection(h)
                return L4._inject(h, layer.mlp(x), inject)

            fns.append(("att", (mx.compile(pre), mx.compile(post))))
    spec._compiled = fns
    spec._mixer = mx.compile(lambda h: spec.inner.hyper_connection_mixer(h))
    spec._head = mx.compile(lambda s: spec.lm.lm_head(s))


def compiled_forward(spec: "Q4Spec", tokens: mx.array, cache: List, last_logits_only: bool = False) -> ForwardOutput:
    tokens = tokens.astype(mx.uint32)
    ids = tokens.astype(mx.int32)[None]
    h = spec.inner.embed_tokens(ids)
    mask = create_attention_mask(h, cache=cache[spec.fa_idx][0])
    h = mx.tile(h, (1, 1, spec.hc))
    chunk = getattr(spec, "async_chunk", 0)
    for i, (layer, c, (kind, fn)) in enumerate(zip(spec.inner.layers, cache, spec._compiled)):
        if chunk and i and i % chunk == 0:
            # start the GPU on the layers built so far while Python builds the rest
            mx.async_eval(h)
        if layer.ple is not None:
            h = h + layer.ple(h, ids, c, mask=None)
        if kind == "lin":
            gdn = layer.linear_attn.gdn
            conv_state = c[0] if c[0] is not None else \
                mx.zeros((1, gdn.conv_kernel_size - 1, gdn.conv_dim), h.dtype)
            state0 = c[1] if c[1] is not None else mx.zeros((1, gdn.n_v, gdn.dv, gdn.dk), mx.float32)
            h, conv_input, state, q, k, v, g, beta = fn(h, conv_state, state0)
            n_conv = gdn.conv_kernel_size - 1
            c[0] = conv_input[:, -n_conv:, :]
            c[1] = state
            if isinstance(c, Q4Cache):
                c.pend = dict(T=tokens.size, conv_input=conv_input, state0=state0,
                              q=q, k=k, v=v, g=g, beta=beta)
        else:
            pre, post = fn
            x, inject = pre(h)
            x = layer.self_attn(x, mask, c)
            h = post(h, x, inject)
    sample = spec._mixer(h)
    logits = spec._head(sample[:, -1:] if last_logits_only else sample)
    return ForwardOutput(tokens, logits[0], h[0], sample[0])
