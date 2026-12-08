"""Correctness of the Qwen4 decode kernels (mlx_spec.q4_kernels) on random weights.

Each kernel is compared with an fp32 reference built from the dequantized
weights (bf16 outputs must be within one bf16 rounding of it, fp32 outputs
within fp32 noise), the recurrence against mlx-lm's own kernel (bitwise), and
the deferred-rollback variants against an explicit rewind (bitwise).

    .venv/bin/python -m pytest tests/test_q4_kernels.py -q        # no checkpoint needed, ~1 min
"""

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_spec import q4_kernels as K

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

BF = mx.bfloat16
BF_TOL = 2.0 ** -8 * 1.3      # half a bf16 ulp is 2^-9 of the value; errors are measured against the max
F32_TOL = 2e-5
D, HC, LR = 2048, 4, 256


def qlin(n, k, bits, group, scale=0.05, lead=()):
    """Random affine-quantized weight (weight, scales bf16, biases bf16) and its fp32 dequantization."""
    w = mx.random.normal(lead + (n, k)) * scale
    flat = w.reshape(-1, k)
    q, s, b = mx.quantize(flat, group, bits)
    s, b = s.astype(BF), b.astype(BF)
    deq = mx.dequantize(q, s.astype(mx.float32), b.astype(mx.float32), group_size=group, bits=bits)
    sh = lambda a: a.reshape(lead + (n, a.shape[-1]))
    return K.QW(sh(q), sh(s), sh(b), bits, group), deq.reshape(lead + (n, k))


# formats of the dense matrices the kernels read (the checkpoint ships 8-bit group 64 / 128)
FORMATS = [(8, 64), (8, 128), (6, 64), (5, 64), (5, 32), (4, 64), (4, 32)]


def rel(got, ref):
    got = got.astype(mx.float32).reshape(ref.shape)
    ref = ref.astype(mx.float32)
    return (mx.abs(got - ref).max() / mx.abs(ref).max()).item()


def bf(a):
    a = a.astype(BF)
    mx.eval(a)
    return a


@pytest.fixture(autouse=True)
def _seed():
    mx.random.seed(0)


# ------------------------------------------------------------------ mixer
def ref_hc(h, wt, down, up, n_rows):
    T = h.shape[0]
    x = h.astype(mx.float32).reshape(T, HC, D)
    r = mx.rsqrt((x * x).mean(-1, keepdims=True) + 1e-6)
    normed = (x * r).reshape(T, HC * D) * wt.astype(mx.float32)
    dn = normed @ down.T
    low = nn.silu(dn[:, :LR] / HC)
    gate = mx.sigmoid(low @ up.T).reshape(T, HC, D)
    mixed = (gate * normed.reshape(T, HC, D)).mean(1)
    return mixed, low, 2 * mx.sigmoid(dn[:, LR:] / HC), r.reshape(T, HC)


@pytest.mark.parametrize("T", [1, 3, 4])
@pytest.mark.parametrize("n_rows", [260, 256])
@pytest.mark.parametrize("fmt", FORMATS)
def test_hc_mix(T, n_rows, fmt):
    down, down_f = qlin(n_rows, HC * D, *fmt)
    up, up_f = qlin(HC * D, LR, *fmt, scale=0.2)
    wt = bf(1 + 0.1 * mx.random.normal((HC * D,)))
    h = bf(mx.random.normal((T, HC * D)) * mx.random.uniform(0.2, 3, (T, 1)))
    for kp in (4, 8):
        mixed, aux = K.hc_mix(h, wt, down, up, n_rows=n_rows, kp=kp)
        rm, rl, ri, rr = ref_hc(h, wt, down_f, up_f, n_rows)
        assert mixed.dtype == BF and rel(mixed, rm) < BF_TOL
        assert rel(aux[:, :LR], rl) < F32_TOL
        n_pad = aux.shape[1] - HC
        assert rel(aux[:, n_pad:], rr) < F32_TOL
        if n_rows > LR:
            assert rel(aux[:, LR:n_rows], ri) < F32_TOL


def test_hc_inject():
    T = 3
    h, o = bf(mx.random.normal((T, HC * D))), bf(mx.random.normal((T, D)))
    aux = mx.random.uniform(0, 2, (T, 264))
    hn = K.hc_inject(h, o, aux)
    ref = (h.astype(mx.float32).reshape(T, HC, D) + o.astype(mx.float32)[:, None] * aux[:, LR:LR + HC][..., None])
    assert rel(hn, ref.reshape(T, -1)) < BF_TOL


# -------------------------------------------------------------------- MoE
E, HID, TOPK = 32, 512, 8


def moe_weights(fmt=(8, 128)):
    w = dict(router=bf(mx.random.normal((E, D)) * 0.05))
    w["sg"], w["sg_f"] = qlin(HID, D, *fmt)
    w["su"], w["su_f"] = qlin(HID, D, *fmt)
    w["sd"], w["sd_f"] = qlin(D, HID, *fmt)
    w["ssg"], w["ssg_f"] = qlin(1, D, 8, 64)
    w["eg"], w["eg_f"] = qlin(HID, D, 4, 64, lead=(E,))
    w["eu"], w["eu_f"] = qlin(HID, D, 4, 64, lead=(E,))
    w["ed"], w["ed_f"] = qlin(D, HID, 4, 64, lead=(E,))
    return w


def ref_moe(w, x, h, aux):
    T = x.shape[0]
    xf = x.astype(mx.float32)
    logits = xf @ w["router"].astype(mx.float32).T
    idx = mx.argsort(-logits, axis=-1)[:, :TOPK]
    wts = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    sh = nn.silu(xf @ w["sg_f"].T) * (xf @ w["su_f"].T)
    sgt = mx.sigmoid(xf @ w["ssg_f"].T)[:, 0]
    hid, o = [], []
    for t in range(T):
        ht, ot = [], sgt[t] * (sh[t] @ w["sd_f"].T)
        for e in range(TOPK):
            ex = idx[t, e].item()
            hh = nn.silu(xf[t] @ w["eg_f"][ex].T) * (xf[t] @ w["eu_f"][ex].T)
            ht.append(hh)
            ot = ot + wts[t, e] * (hh @ w["ed_f"][ex].T)
        hid.append(mx.stack(ht))
        o.append(ot)
    o = mx.stack(o)
    hn = (h.astype(mx.float32).reshape(T, HC, D) + o[:, None] * aux[:, LR:LR + HC][..., None]).reshape(T, -1)
    return logits, idx, wts, sh, sgt, mx.stack(hid), hn


@pytest.mark.parametrize("T", [1, 2, 4])
@pytest.mark.parametrize("fmt", FORMATS)
def test_moe(T, fmt):
    w = moe_weights(fmt)
    base = mx.random.normal((1, D))
    x = bf((base + 0.5 * mx.random.normal((T, D))) * 0.6)     # correlated rows: shared experts
    h = bf(mx.random.normal((T, HC * D)))
    aux = mx.random.uniform(0.5, 1.5, (T, 264))
    r_logits, r_idx, r_wts, r_sh, r_sgt, r_hid, r_hn = ref_moe(w, x, h, aux)

    logits, sh, sgt = K.moe_in(x, w["router"], w["sg"], w["su"], w["ssg"])
    assert rel(logits, r_logits) < F32_TOL and rel(sh, r_sh) < F32_TOL and rel(sgt, r_sgt) < F32_TOL
    idx, wts = K.moe_route(logits, TOPK)
    assert mx.array_equal(idx, r_idx.astype(mx.uint32)) and rel(wts, r_wts) < F32_TOL
    hid = K.moe_expert_in(x, idx, w["eg"], w["eu"])
    assert rel(hid, r_hid) < F32_TOL
    hn = K.moe_out(hid, wts, idx, sh, sgt, w["ed"], w["sd"], h, aux)
    assert hn.dtype == BF and rel(hn, r_hn) < BF_TOL

    # distinct experts read once: same routing, same activations
    idx2, wts2, ulist, umap = K.moe_route_u(logits, TOPK)
    assert mx.array_equal(idx2, idx) and mx.array_equal(wts2, wts)
    ul, um, ix = ulist.tolist(), umap.tolist(), idx.tolist()
    nu = sum(u != 0xFFFFFFFF for u in ul)
    assert sorted(ul[:nu]) == sorted({e for row in ix for e in row})
    for u in range(nu):
        for t in range(T):
            assert (um[u][t] >= 0 and ix[t][um[u][t]] == ul[u]) or (um[u][t] == -1 and ul[u] not in ix[t])
    hid2 = K.moe_expert_in_u(x, ulist, umap, w["eg"], w["eu"], TOPK)
    assert mx.array_equal(hid2, hid)


# ------------------------------------------------------------ gated delta
HK, HV, DK, CD, KS = 16, 32, 128, 8192, 4


def gdn_weights(fmt=(8, 64)):
    w = {}
    w["qkv"], w["qkv_f"] = qlin(CD, D, *fmt)
    w["a"], w["a_f"] = qlin(HV, D, 8, 64)
    w["b"], w["b_f"] = qlin(HV, D, 8, 64)
    w["out"], w["out_f"] = qlin(D, HV * DK, *fmt)
    w["conv"] = bf(mx.random.normal((CD, KS, 1)) * 0.5)
    w["A_log"], w["dt_bias"] = bf(mx.random.normal((HV,))), bf(mx.random.normal((HV,)))
    w["nw"] = bf(1 + 0.1 * mx.random.normal((DK,)))
    return w


def ref_gdn_in(w, x, conv_state):
    """fp32 conv / norm on the stored (bf16) projections, as the stock layer computes them."""
    T = x.shape[0]
    xf = x.astype(mx.float32)
    qkv = (xf @ w["qkv_f"].T).astype(BF)
    a = (xf @ w["a_f"].T).astype(BF)
    b = (xf @ w["b_f"].T).astype(BF)
    ci = mx.concatenate([conv_state, qkv]).astype(mx.float32)
    wf = w["conv"].astype(mx.float32)[:, :, 0]
    co = nn.silu(sum(ci[j:j + T] * wf[:, j] for j in range(KS)))
    q, k, v = mx.split(co, [HK * DK, 2 * HK * DK], axis=-1)
    q, k, v = q.reshape(1, T, HK, DK), k.reshape(1, T, HK, DK), v.reshape(1, T, HV, DK)
    inv = DK ** -0.5
    eps = 1e-6 * inv * inv
    q = inv * inv * q * mx.rsqrt((q * q).mean(-1, keepdims=True) + eps)
    k = inv * k * mx.rsqrt((k * k).mean(-1, keepdims=True) + eps)
    sp = nn.softplus(a + w["dt_bias"])
    g = mx.exp(-mx.exp(w["A_log"].astype(mx.float32)) * sp)
    return qkv, q, k, v, g[None], mx.sigmoid(b)[None]


def run_gdn_in(w, x, conv_state, replay=None):
    return K.gdn_in(x, w["qkv"], w["a"], w["b"], conv_state, w["conv"], w["A_log"], w["dt_bias"], replay=replay)


@pytest.mark.parametrize("T", [1, 2, 5, 6])
@pytest.mark.parametrize("fmt", FORMATS)
def test_gdn_in(T, fmt):
    w = gdn_weights(fmt)
    x = bf(mx.random.normal((T, D)) * 0.5)
    cs = bf(mx.random.normal((KS - 1, CD)) * 2)
    q, k, v, g, beta, conv_new, qkv = run_gdn_in(w, x, cs)
    r_qkv, r_q, r_k, r_v, r_g, r_beta = ref_gdn_in(w, x, cs)
    assert rel(qkv, r_qkv) < BF_TOL
    # conv / norm of the kernel's own stored projection (a rounding tie in qkv would otherwise count twice)
    ci = mx.concatenate([cs, qkv])
    wf = w["conv"].astype(mx.float32)[:, :, 0]
    co = nn.silu(sum(ci.astype(mx.float32)[j:j + T] * wf[:, j] for j in range(KS)))
    assert rel(v, co[:, 2 * HK * DK:]) < BF_TOL
    assert rel(q, r_q) < 3 * BF_TOL and rel(k, r_k) < 3 * BF_TOL
    assert rel(g, r_g) < 2e-2 and rel(beta, r_beta) < 2e-2     # through a bf16 a / b that may round differently
    assert mx.array_equal(conv_new[0], ci[-(KS - 1):])


@pytest.mark.parametrize("T", [4, 6])
@pytest.mark.parametrize("fmt", FORMATS)
def test_gdn_rec_and_out(fmt, T):
    from mlx_lm.kernels.gated_delta import gated_delta_kernel

    w = gdn_weights(fmt)
    x = bf(mx.random.normal((T, D)) * 0.5)
    cs = bf(mx.random.normal((KS - 1, CD)) * 2)
    q, k, v, g, beta, _, _ = run_gdn_in(w, x, cs)
    s0 = mx.random.normal((1, HV, DK, DK)) * 0.1
    z = bf(mx.random.normal((1, T, HV * DK)))
    for act in ("sigmoid", "silu"):
        u, st = K.gdn_rec(q, k, v, g, beta, s0, z, w["nw"], act=act)
        y, st_ref = gated_delta_kernel(q, k, v, g, beta, s0)
        assert mx.array_equal(st, st_ref)                       # bit-identical state: rollback may replay with either
        yf = y.astype(mx.float32)
        gate = (mx.sigmoid if act == "sigmoid" else nn.silu)(z.astype(mx.float32).reshape(1, T, HV, DK))
        u_ref = yf * mx.rsqrt((yf * yf).mean(-1, keepdims=True) + 1e-6) * w["nw"].astype(mx.float32) * gate
        assert rel(u, u_ref.reshape(1, T, -1)) < BF_TOL
    h = bf(mx.random.normal((T, HC * D)))
    aux = mx.random.uniform(0.5, 1.5, (T, 264))
    hn = K.gdn_out(u, w["out"], h, aux)
    o = u.astype(mx.float32)[0] @ w["out_f"].T
    ref = (h.astype(mx.float32).reshape(T, HC, D) + o[:, None] * aux[:, LR:LR + HC][..., None]).reshape(T, -1)
    assert rel(hn, ref) < BF_TOL


@pytest.mark.parametrize("n_keep", [1, 2, 4])
def test_deferred_rollback(n_keep):
    """Pass A over 4 tokens, keep n_keep, pass B: folding the rewind into B's
    kernels equals rewinding explicitly first."""
    from mlx_lm.kernels.gated_delta import gated_delta_kernel

    w = gdn_weights()
    xa, xb = bf(mx.random.normal((4, D)) * 0.5), bf(mx.random.normal((3, D)) * 0.5)
    cs0 = bf(mx.random.normal((KS - 1, CD)) * 2)
    s0 = mx.random.normal((1, HV, DK, DK)) * 0.1
    zb = bf(mx.random.normal((1, 3, HV * DK)))
    qa, ka, va, ga, ba, _, qkva = run_gdn_in(w, xa, cs0)

    # explicit rewind
    cs1 = mx.contiguous(mx.concatenate([cs0, qkva])[n_keep:n_keep + KS - 1])
    _, s1 = gated_delta_kernel(qa[:, :n_keep], ka[:, :n_keep], va[:, :n_keep], ga[:, :n_keep], ba[:, :n_keep], s0)
    plain = run_gdn_in(w, xb, cs1)
    u1, st1 = K.gdn_rec(*plain[:5], s1, zb, w["nw"])

    nk = mx.array([n_keep], mx.uint32)
    *folded, conv_mid = run_gdn_in(w, xb, cs0, replay=(qkva, nk))
    u2, st2, s_mid = K.gdn_rec(*folded[:5], s0, zb, w["nw"], replay=(ka, va, ga, ba, nk))
    for a, b in zip(folded, plain):
        assert mx.array_equal(a, b)
    assert mx.array_equal(conv_mid[0], cs1) and mx.array_equal(s_mid, s1)
    assert mx.array_equal(u2, u1) and mx.array_equal(st2, st1)


# ---------------------------------------------------------------- attention
@pytest.mark.parametrize("T", [1, 3, 4, 5, 6])
@pytest.mark.parametrize("fmt", [(8, 64), (6, 64), (5, 64), (4, 32)])
def test_attention(T, fmt):
    NH, NKV, HD, IKD = 16, 2, 256, 128
    q_w, q_f = qlin(2 * NH * HD, D, *fmt)
    k_w, k_f = qlin(NKV * HD, D, *fmt)
    v_w, v_f = qlin(NKV * HD, D, *fmt)
    i_w, i_f = qlin(4 * IKD + IKD, D, *fmt)
    o_w, o_f = qlin(D, NH * HD, *fmt)
    qn, kn = bf(1 + 0.1 * mx.random.normal((HD,))), bf(1 + 0.1 * mx.random.normal((HD,)))
    x = bf(mx.random.normal((T, D)) * 0.5)
    off = 1234
    rope = nn.RoPE(64, base=1e6)
    q, sg, k, v, ik = K.att_in(x, q_w, k_w, v_w, i_w, qn, kn, mx.array([off], mx.uint32), rope_base=1e6)

    xf = x.astype(mx.float32)
    pq = (xf @ q_f.T).astype(BF).astype(mx.float32).reshape(T, NH, 2 * HD)
    rq, rgate = pq[..., :HD], pq[..., HD:]
    norm = lambda a, w: a * mx.rsqrt((a * a).mean(-1, keepdims=True) + 1e-6) * w.astype(mx.float32)
    rq = rope(norm(rq, qn).transpose(1, 0, 2)[None], offset=off)                      # [1, NH, T, HD]
    pk = (xf @ k_f.T).astype(BF).astype(mx.float32).reshape(T, NKV, HD)
    rk = rope(norm(pk, kn).transpose(1, 0, 2)[None], offset=off)
    rv = (xf @ v_f.T).reshape(T, NKV, HD).transpose(1, 0, 2)[None]
    assert rel(q, rq) < 2 * BF_TOL and rel(k, rk) < 2 * BF_TOL and rel(v, rv) < BF_TOL
    assert rel(sg, mx.sigmoid(rgate).reshape(T, -1)) < 2e-2          # through a bf16 gate that may round differently
    assert rel(ik, (xf @ i_f.T)[:, 4 * IKD:][None]) < BF_TOL

    # with the indexer queries: the same projections, plus the queries normed and rotated like q
    inw = bf(1 + 0.1 * mx.random.normal((IKD,)))
    *same, iq = K.att_in(x, q_w, k_w, v_w, i_w, qn, kn, mx.array([off], mx.uint32), rope_base=1e6, iq_norm=inw)
    for got, want in zip(same, (q, sg, k, v, ik)):
        assert mx.array_equal(got, want)
    pi = (xf @ i_f.T)[:, :4 * IKD].astype(BF).astype(mx.float32).reshape(T, 4, IKD)
    ri = rope(norm(pi, inw).astype(BF).astype(mx.float32).transpose(1, 0, 2)[None], offset=off)[0]   # [4, T, IKD]
    assert iq.shape == (4, T, IKD) and iq.dtype == mx.float32 and rel(iq, ri) < 2 * BF_TOL
    assert mx.array_equal(iq, iq.astype(BF).astype(mx.float32))      # stored as mlx-lm would

    a = bf(mx.random.normal((1, NH, T, HD)))
    h = bf(mx.random.normal((T, HC * D)))
    aux = mx.random.uniform(0.5, 1.5, (T, 264))
    hn = K.att_out(a, sg, o_w, h, aux)
    xo = a.astype(mx.float32)[0].transpose(1, 0, 2).reshape(T, -1) * sg
    o = xo @ o_f.T
    ref = (h.astype(mx.float32).reshape(T, HC, D) + o[:, None] * aux[:, LR:LR + HC][..., None]).reshape(T, -1)
    assert rel(hn, ref) < BF_TOL


# ------------------------------------------------- sparse attention (indexer)
def ref_select(sc, off0, T, topk, r, W):
    """Numpy reference of idx_select: per query the topk best complete blocks
    (ties: the earlier block) in position order, then its own block."""
    import numpy as np

    out = np.full((T, W), -1, np.int64)
    for t in range(T):
        p = off0 + t
        nc = (p + 1) // r
        k = min(topk, nc)
        key = np.where(sc[t, :nc] > 0, sc[t, :nc], 0).astype(np.float32).view(np.uint32).astype(np.int64)
        picks = np.sort(np.lexsort((np.arange(nc), -key))[:k])
        out[t, : k * r] = (picks[:, None] * r + np.arange(r)).reshape(-1)
        own = nc * r + np.arange(r)
        out[t, topk * r: (topk + 1) * r] = np.where(own <= p, own, -1)
    return out


@pytest.mark.parametrize("N,T,rows,zeros", [
    (2046, 3, 4096, 0.0),      # the first query has fewer complete blocks than picks
    (2049, 1, 4096, 0.9),      # most scores exactly 0: ties at the cut
    (5001, 4, 8192, 0.5),
    (5002, 1, 8192, 0.97),
    (16000, 3, 16384, 0.0),
    (40000, 2, 40004, 0.0),    # a buffer that is not a multiple of anything
    (65530, 6, 65536, 0.3),
])
def test_indexer_selection(N, T, rows, zeros):
    import numpy as np

    NIQ, IK, r = 4, 128, 4
    rng = np.random.default_rng(N)
    iq = rng.standard_normal((NIQ, T, IK)).astype(np.float32)
    bk = rng.standard_normal((1, 1, rows, IK)).astype(np.float32)
    bk[0, 0, rng.random(rows) < zeros] = 0.0
    bkm = bf(mx.array(bk))
    meta = mx.array([N, rows // r, rows], mx.uint32)
    sc = K.idx_score(mx.array(iq), bkm, meta, ratio=r)
    sel = K.idx_select(sc, meta, topk=512, ratio=r)
    nb = (N + T) // r
    keys = np.array(bkm.astype(mx.float32))[0, 0, r - 1::r][:nb]
    ref = np.maximum(np.einsum("htd,bd->thb", iq, keys), 0).sum(1)
    got = np.array(sc)[:, :nb]
    assert np.abs(got - ref).max() / np.abs(ref).max() < F32_TOL
    assert sel.shape == (T, 2304) and sel.dtype == mx.int32
    assert np.array_equal(np.array(sel), ref_select(got, N, T, 512, r, 2304))


@pytest.mark.parametrize("impl", ["matrix", "lanes"])
@pytest.mark.parametrize("N,T,rows", [(2049, 1, 4096), (5000, 3, 8192), (5003, 6, 8192), (30001, 2, 32768)])
def test_sparse_attention(N, T, rows, impl):
    import numpy as np

    rng = np.random.default_rng(N)
    q, keys, vals = (bf(mx.array(rng.standard_normal(sh).astype(np.float32)))
                     for sh in ((1, 16, T, 256), (1, 2, rows, 256), (1, 2, rows, 256)))
    meta = mx.array([N, rows // 4, rows], mx.uint32)
    sel = K.idx_select(mx.array(rng.standard_normal((T, rows // 4)).astype(np.float32)), meta)
    scale = 0.25                                   # sharper than the model's 1 / 16: a few keys carry the weight
    a = K.att_sparse(q, keys, vals, sel, meta, scale=scale, impl=impl)
    assert a.shape == (1, 16, T, 256) and a.dtype == BF
    qn, kn, vn = (np.array(x.astype(mx.float32)) for x in (q, keys, vals))
    sn = np.array(sel)
    ref = np.zeros((16, T, 256), np.float32)
    for t in range(T):
        ix = sn[t][sn[t] >= 0]
        for h in range(16):
            lg = (kn[0, h // 8, ix] @ qn[0, h, t]) * scale
            w = np.exp(lg - lg.max())
            ref[h, t] = (w / w.sum()) @ vn[0, h // 8, ix]
    assert rel(a[0], mx.array(ref)) < BF_TOL


# ------------------------------------------------------------ requantization
def test_parse_dense():
    from mlx_spec import qwen4

    assert qwen4.parse_dense("") == {}
    assert qwen4.parse_dense("all=6") == {g: (6, 64) for g in ("gdn", "hc", "att", "shared")}
    assert qwen4.parse_dense("gdn=5,hc=6:32,head=5") == {"gdn": (5, 64), "hc": (6, 32), "head": (5, 64)}
    with pytest.raises(ValueError):
        qwen4.parse_dense("experts=3")


@pytest.mark.parametrize("fmt", [(6, 64), (5, 64), (4, 32)])
def test_requantized_weight_matches_stock_matmul(fmt):
    """A matrix requantized the way ``qwen4.requantize`` does it: the kernel's
    read of it agrees with ``mx.quantized_matmul`` on the same packed weights."""
    bits, group = fmt
    (q8, s8, b8, _, _), _ = qlin(D, HV * DK, 8, 64)
    w = mx.dequantize(q8, s8.astype(mx.float32), b8.astype(mx.float32), group_size=64, bits=8)
    q, s, b = mx.quantize(w, group, bits)
    qw = K.QW(q, s.astype(BF), b.astype(BF), bits, group)
    T = 2
    u = bf(mx.random.normal((1, T, HV * DK)))
    h = bf(mx.zeros((T, HC * D)))
    aux = mx.ones((T, 264))
    hn = K.gdn_out(u, qw, h, aux)                       # h = 0, inject = 1: every stream holds W u
    ref = mx.quantized_matmul(u.astype(mx.float32)[0], q, s, b, transpose=True, group_size=group, bits=bits)
    assert rel(hn.reshape(T, HC, D)[:, 0], ref) < BF_TOL
