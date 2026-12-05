"""Qwen4 decode / verify passes (T <= MAX_T rows) on the hand-written kernels.

``install(spec)`` prepares one fused function per layer from ``q4_kernels``;
``Q4Spec.forward`` then uses ``fast_forward`` for short passes and the stock
(compiled) path for prefill. Per linear-attention layer the GPU runs 11
dependent stages instead of ~60 small ops::

    hc_down -> hc_up -> [gdn_in | in_proj_z] -> gdn_rec -> gdn_out
            -> hc_down -> hc_up -> moe_in -> moe_route -> moe_expert_in -> moe_out

Attention layers keep mlx-lm's attention (KV cache, indexer) between the same
mixer and MoE kernels. Results equal the stock modules up to bf16 rounding (the
kernels compute in fp32 and round only stored values); the recurrent state
update is bit-identical to mlx-lm's kernel, so rollback replays with it.
"""

from __future__ import annotations

from typing import List

import mlx.core as mx
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.cache import KVCache

from . import q4_kernels as K
from .model import ForwardOutput

MAX_T = 6


def _q(m):
    return K.QW(m.weight, m.scales, m.biases, m.bits, m.group_size)


def _check(m, bits, group, what):
    """``bits`` / ``group``: a value or the allowed values."""
    bits = bits if isinstance(bits, tuple) else (bits,)
    group = group if isinstance(group, tuple) else (group,)
    ok = hasattr(m, "bits") and m.bits in bits and m.group_size in group \
        and getattr(m, "mode", "affine") == "affine" and m.scales.dtype == mx.bfloat16
    if not ok:
        raise ValueError(f"q4_fast: {what} is not {bits}-bit group {group} affine bf16")


DENSE_BITS, DENSE_GROUPS = (4, 5, 6, 8), (32, 64, 128)   # what q4_unpack8 reads


class _HC:
    """A ``GatedResidual`` on ``hc_mix``."""

    def __init__(self, m):
        _check(m.input_mix_weight_down, DENSE_BITS, DENSE_GROUPS, "hc down")
        _check(m.input_mix_weight_up, DENSE_BITS, DENSE_GROUPS, "hc up")
        self.wt = m.hc_norm.weight
        self.down, self.up = _q(m.input_mix_weight_down), _q(m.input_mix_weight_up)
        self.n = m.input_mix_weight_down.weight.shape[0]
        self.eps = m.hc_norm.eps

    def __call__(self, h):
        return K.hc_mix(h, self.wt, self.down, self.up, n_rows=self.n, eps=self.eps)


class _MoE:
    """A ``SparseMoeBlock`` plus the residual inject that follows it."""

    def __init__(self, m):
        se, sw = m.shared_expert, m.switch_mlp
        for x in (se.gate_proj, se.up_proj, se.down_proj):
            _check(x, se.gate_proj.bits, se.gate_proj.group_size, "shared expert")
        _check(se.gate_proj, DENSE_BITS, DENSE_GROUPS, "shared expert")
        _check(m.shared_expert_gate, 8, 64, "shared expert gate")
        for x in (sw.gate_proj, sw.up_proj, sw.down_proj):
            _check(x, 4, 64, "experts")
        if m.gate.weight.dtype != mx.bfloat16:
            raise ValueError("q4_fast: router is not bf16")
        self.rw = m.gate.weight
        self.sg, self.su, self.sd, self.ssg = _q(se.gate_proj), _q(se.up_proj), _q(se.down_proj), _q(m.shared_expert_gate)
        self.eg, self.eu, self.ed = _q(sw.gate_proj), _q(sw.up_proj), _q(sw.down_proj)
        self.top_k = m.top_k

    def __call__(self, x, h, aux):
        logits, sh, sgt = K.moe_in(x, self.rw, self.sg, self.su, self.ssg)
        if x.shape[0] == 1:
            idx, wts = K.moe_route(logits, self.top_k)
            hid = K.moe_expert_in(x, idx, self.eg, self.eu)
        else:  # read each distinct expert once for all the rows routed to it
            idx, wts, ulist, umap = K.moe_route_u(logits, self.top_k)
            hid = K.moe_expert_in_u(x, ulist, umap, self.eg, self.eu, self.top_k)
        return K.moe_out(hid, wts, idx, sh, sgt, self.ed, self.sd, h, aux)


class _Lin:
    def __init__(self, layer, gdn):
        g = self.g = gdn
        for x in (g.in_proj_qkv, g.out_proj):
            _check(x, DENSE_BITS, DENSE_GROUPS, "gated-delta projection")
        for x in (g.in_proj_a, g.in_proj_b):
            _check(x, 8, 64, "gated-delta a / b projection")
        self.hc_a, self.hc_m, self.moe = _HC(layer.attn_hyper_connection), _HC(layer.mlp_hyper_connection), _MoE(layer.mlp)
        self.qkv, self.a, self.b, self.out = _q(g.in_proj_qkv), _q(g.in_proj_a), _q(g.in_proj_b), _q(g.out_proj)
        self.fn = mx.compile(self._fn)
        self.fn_replay = mx.compile(self._fn_replay)

    def _fn(self, h, conv_state, state0):
        """h [T, hc * d]; conv_state [1, ks - 1, conv_dim]; state0 [1, n_v, dv, dk] f32."""
        return self._run(h, conv_state, state0, None, None)

    def _fn_replay(self, h, conv_state, state0, pqkv, pk, pv, pg, pbeta, nk):
        """As ``_fn`` after a deferred rollback: ``conv_state`` / ``state0`` are those
        in front of the previous pass, ``p*`` its projections and recurrence inputs,
        ``nk`` (uint32 [1]) the number of its tokens that were kept. Also returns the
        conv window and state in front of this pass."""
        return self._run(h, conv_state, state0, (pqkv, nk), (pk, pv, pg, pbeta, nk))

    def _run(self, h, conv_state, state0, rep_in, rep_rec):
        g = self.g
        x, aux = self.hc_a(h)
        z = g.in_proj_z(x[None])
        q, k, v, gg, beta, conv_new, qkv, *mid = K.gdn_in(
            x, self.qkv, self.a, self.b, conv_state.reshape(-1, g.conv_dim), g.conv1d.weight, g.A_log, g.dt_bias,
            n_k=g.n_k, n_v=g.n_v, dk=g.dk, replay=rep_in)
        u, state, *smid = K.gdn_rec(q, k, v, gg, beta, state0, z, g.norm.weight, eps=g.norm.eps,
                                    act=g.norm.activation, replay=rep_rec)
        h = K.gdn_out(u, self.out, h, aux)
        x, aux = self.hc_m(h)
        h = self.moe(x, h, aux)
        return (h, conv_new, state, q, k, v, gg, beta, qkv, *mid, *smid)


class _Att:
    """An attention layer: mixer -> attention -> mixer -> MoE.

    While the context fits the indexer's token budget (no sparse selection) the
    attention itself runs on ``att_in`` / ``att_out`` around MLX's SDPA; the KV
    and indexer caches are updated exactly as mlx-lm does, so a longer context
    just continues on the stock attention.
    """

    def __init__(self, layer):
        self.attn = attn = layer.self_attn
        self.hc_a, self.hc_m, self.moe = _HC(layer.attn_hyper_connection), _HC(layer.mlp_hyper_connection), _MoE(layer.mlp)
        self.pre = mx.compile(lambda h: self.hc_a(h))
        self.post = mx.compile(self._post)
        ind, rope = attn.indexer, attn.rope
        projs = (attn.q_proj, attn.k_proj, attn.v_proj, ind.index_qk_proj)
        self.fused = (
            all(hasattr(m, "bits") and (m.bits, m.group_size) == (projs[0].bits, projs[0].group_size)
                and m.bits in DENSE_BITS and m.group_size in DENSE_GROUPS and m.scales.dtype == mx.bfloat16
                for m in projs)
            and hasattr(attn.o_proj, "bits") and attn.o_proj.bits in DENSE_BITS
            and attn.o_proj.group_size in DENSE_GROUPS
            and (attn.head_dim, ind.head_dim) == (256, 128)
            and not rope.traditional and rope.scale == 1.0 and getattr(rope, "_freqs", None) is None
            and attn.q_norm.group_size is None and attn.k_norm.group_size is None
        )
        if self.fused:
            self.q, self.k, self.v, self.i, self.o = (_q(m) for m in (*projs, attn.o_proj))
            self.f_in = mx.compile(self._in)
            self.f_post = mx.compile(self._post_fused)

    def _post(self, h, o, aux):
        h = K.hc_inject(h, o, aux)
        x, aux = self.hc_m(h)
        return self.moe(x, h, aux)

    def _in(self, h, off):
        attn = self.attn
        x, aux = self.hc_a(h)
        q, sg, k, v, ik = K.att_in(
            x, self.q, self.k, self.v, self.i, attn.q_norm.weight, attn.k_norm.weight, off,
            n_heads=attn.n_heads, n_kv=attn.n_kv_heads, rope_dims=attn.rope.dims, rope_base=attn.rope.base,
            eps=attn.q_norm.eps)
        return q, sg, k, v, ik, aux

    def _post_fused(self, h, a, sg, aux):
        h = K.att_out(a, sg, self.o, h, aux)
        x, aux = self.hc_m(h)
        return self.moe(x, h, aux)

    def can_fuse(self, c, T: int) -> bool:
        return self.fused and type(c[0]) is KVCache and c[0].offset + T <= self.attn.indexer.token_budget

    def __call__(self, h, mask, c, off=None):
        """h [T, hc * d]; ``c``: CacheList(KV cache, indexer cache). ``off`` (uint32
        [1] array, fused path only): RoPE position of the first row when it is not
        the cache length (a draft step placed behind rows that will be dropped)."""
        attn, T = self.attn, h.shape[0]
        kv, idx = c[0], c[1]
        if self.can_fuse(c, T):
            q, sg, k, v, ik, aux = self.f_in(h, off if off is not None else mx.array([kv.offset], mx.uint32))
            k, v = kv.update_and_fetch(k, v)
            attn.indexer._update_cache(ik, idx, None)
            # nothing reads the indexer cache here: keep its graph from growing (as mlx-lm does)
            kv.keys = mx.depends(kv.keys, (idx.keys, idx.values))
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=mask)
            return self.f_post(h, a, sg, aux)
        if off is not None:
            raise ValueError("q4_fast: a position override needs the fused attention path")
        x, aux = self.pre(h)
        o = attn(x[None], mask, c)
        return self.post(h, o.reshape(T, -1), aux)


def install(spec) -> None:
    """Prepare the fused per-layer functions; raises if the checkpoint's layout
    (quantization bits / groups, dims) is not the one the kernels are written for."""
    from .qwen4 import RollbackGDN4

    a = spec.args
    if (a.hidden_size, a.hc_count, a.hc_lowrank, a.linear_key_head_dim, a.linear_value_head_dim,
            a.linear_num_value_heads) != (2048, 4, 256, 128, 128, 32):
        raise ValueError("q4_fast: unsupported model dims")
    fast = []
    for layer in spec.inner.layers:
        if layer.layer_type == "linear_attention":
            gdn = layer.linear_attn.gdn if isinstance(layer.linear_attn, RollbackGDN4) else layer.linear_attn
            fast.append(_Lin(layer, gdn))
        else:
            fast.append(_Att(layer))
    mixer = _HC(spec.inner.hyper_connection_mixer)
    spec._fast_mixer = mx.compile(lambda h: mixer(h)[0])
    spec._fast_head = mx.compile(lambda s: spec.lm.lm_head(s))
    spec._fast = fast
    spec.async_chunk = 4


def fast_forward(spec, tokens: mx.array, cache: List) -> ForwardOutput:
    from .qwen4 import Q4Cache

    tokens = tokens.astype(mx.uint32)
    ids = tokens.astype(mx.int32)[None]
    T = tokens.size
    h = spec.inner.embed_tokens(ids)
    mask = create_attention_mask(h, cache=cache[spec.fa_idx][0])
    h = mx.tile(h, (1, 1, spec.hc)).reshape(T, -1)
    chunk = getattr(spec, "async_chunk", 0)
    nk = None
    for i, (layer, c, f) in enumerate(zip(spec.inner.layers, cache, spec._fast)):
        if chunk and i and i % chunk == 0:
            mx.async_eval(h)  # the GPU starts on these layers while Python builds the rest
        if layer.ple is not None:
            if i:
                # the n-gram lookup is CPU + SSD work (0.4-1.3 ms): give the GPU the layers before it meanwhile
                mx.async_eval(h)
            h = (h[None] + layer.ple(h[None], ids, c, mask=None)).reshape(T, -1)
        if isinstance(f, _Lin):
            g = f.g
            defer = getattr(c, "defer", None)
            if defer is not None:
                # rollback of the previous pass, folded into this one
                (p, n_keep), c.defer = defer, None
                if nk is None or nk[0] != n_keep:
                    nk = (n_keep, mx.array([n_keep], mx.uint32))
                h, conv_new, state, q, k, v, gg, beta, qkv, conv_state, state0 = f.fn_replay(
                    h, p["conv_state"], p["state0"], p["qkv"], p["k"], p["v"], p["g"], p["beta"], nk[1])
            else:
                conv_state = c[0] if c[0] is not None else mx.zeros((1, g.conv_kernel_size - 1, g.conv_dim), h.dtype)
                state0 = c[1] if c[1] is not None else mx.zeros((1, g.n_v, g.dv, g.dk), mx.float32)
                h, conv_new, state, q, k, v, gg, beta, qkv = f.fn(h, conv_state, state0)
            c[0] = conv_new
            c[1] = state
            if isinstance(c, Q4Cache):
                c.pend = dict(T=T, conv_state=conv_state, qkv=qkv, state0=state0, q=q, k=k, v=v, g=gg, beta=beta)
        else:
            h = f(h, mask, c)
    sample = spec._fast_mixer(h)
    logits = spec._fast_head(sample[None])
    return ForwardOutput(tokens, logits[0], h, sample)
