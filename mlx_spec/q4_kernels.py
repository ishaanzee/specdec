"""Hand-written Metal kernels for Qwen4-35B-A3B decode / verify passes (T <= 8).

The stock graph spends ~350 us per layer on top of its weight reads in ~60
small ops (norms, activations, slices, gathers, 32-row matvecs). These kernels
do each block in a few dispatches and compute in fp32, rounding only where a
result is stored as bf16:

* ``hc_down`` + ``hc_up``: one ``GatedResidual`` (hyper-connection mixer). The
  per-stream RMS norm is folded into the down matvec (the lanes of a simdgroup
  load all of ``h`` anyway). ``hc_inject`` is the residual add
  ``h + o * inject`` of a sublayer.
* ``gdn_mid`` / ``gdn_post``: the gated-delta layer around its matvecs and the
  recurrence kernel: conv + silu + q/k norm + g/beta, and gated RMS norm.
* ``moe_in`` / ``moe_route`` / ``moe_expert_in`` / ``moe_out``: the MoE block.

Every kernel takes T as a template constant and reads each weight once for all
T rows (except the per-row experts).
"""

from __future__ import annotations

import hashlib
from typing import Dict, Tuple

import mlx.core as mx

_HEADER = """
#include <metal_simdgroup>
inline float q4_sigmoid(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
inline float q4_silu(float x) { return x * q4_sigmoid(x); }
"""

_KERNELS: Dict[Tuple, object] = {}


def _kernel(name: str, inputs, outputs, source: str):
    key = (name, source)
    k = _KERNELS.get(key)
    if k is None:
        # metal_kernel caches compiled libraries by name: tie the name to the source
        tag = hashlib.sha1(source.encode()).hexdigest()[:10]
        k = mx.fast.metal_kernel(name=f"q4_{name}_{tag}", input_names=list(inputs),
                                 output_names=list(outputs), source=source, header=_HEADER)
        _KERNELS[key] = k
    return k


# Common prologue: lane and simdgroup ids for a grid of (32, n_simdgroups, 1).
_IDS = """
    const uint lane = thread_index_in_simdgroup;
    const uint sg = threadgroup_position_in_grid.y * NSG + simdgroup_index_in_threadgroup;
"""


def _grid(n_sg: int, nsg: int = 2):
    n_tg = (n_sg + nsg - 1) // nsg
    return dict(grid=(32, nsg * n_tg, 1), threadgroup=(32, nsg, 1))


# ------------------------------------------------------------ hyper-connection
def _hc_down_source(eps: float) -> str:
    hval = "float(h[t * KD + k + i])"
    return _IDS + f"""
    constexpr float EPS = {eps!r}f;
    constexpr int V = 8;                 // values per lane per block
    constexpr int BLOCK = 32 * V;
    constexpr int R = 4;                 // weight rows per simdgroup
    constexpr int KD = HC * D;
    constexpr int KG = KD / 64;
    constexpr int NPAD = (N + R - 1) / R * R;
    constexpr int AUXW = NPAD + HC;
    const int row0 = sg * R;
    if (row0 >= N) return;

    float red[NT][R];
    float rr[NT][HC];
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int r = 0; r < R; r++) red[t][r] = 0.0f;

    const device uint32_t* wr[R];
    const device T* sr[R];
    const device T* br[R];
#pragma unroll
    for (int r = 0; r < R; r++) {{
        int row = min(row0 + r, N - 1);
        wr[r] = w + size_t(row) * (KD / 4) + lane * (V / 4);
        sr[r] = scales + row * KG;
        br[r] = biases + row * KG;
    }}

    for (int s = 0; s < HC; s++) {{
        float acc[NT][R];
        float ss[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {{
            ss[t] = 0.0f;
#pragma unroll
            for (int r = 0; r < R; r++) acc[t][r] = 0.0f;
        }}
        for (int blk = 0; blk < D / BLOCK; blk++) {{
            const int k = s * D + blk * BLOCK + int(lane) * V;
            const int g = k / 64;
            float wq[R][V];
            float sc[R];
            float bi[R];
#pragma unroll
            for (int r = 0; r < R; r++) {{
                const device uint32_t* p = wr[r] + (s * D + blk * BLOCK) / 4;
                uint32_t q0 = p[0];
                uint32_t q1 = p[1];
#pragma unroll
                for (int i = 0; i < 4; i++) {{
                    wq[r][i] = float((q0 >> (8 * i)) & 0xffu);
                    wq[r][4 + i] = float((q1 >> (8 * i)) & 0xffu);
                }}
                sc[r] = float(sr[r][g]);
                bi[r] = float(br[r][g]);
            }}
            float wtv[V];
#pragma unroll
            for (int i = 0; i < V; i++) wtv[i] = float(wt[k + i]);
#pragma unroll
            for (int t = 0; t < NT; t++) {{
                float xv[V];
                float xs = 0.0f;
#pragma unroll
                for (int i = 0; i < V; i++) {{
                    float hv = {hval};
                    ss[t] = fma(hv, hv, ss[t]);
                    xv[i] = hv * wtv[i];
                    xs += xv[i];
                }}
#pragma unroll
                for (int r = 0; r < R; r++) {{
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < V; i++) d = fma(xv[i], wq[r][i], d);
                    acc[t][r] += sc[r] * d + bi[r] * xs;
                }}
            }}
        }}
#pragma unroll
        for (int t = 0; t < NT; t++) {{
            float rs = metal::precise::rsqrt(simd_sum(ss[t]) / float(D) + EPS);
            rr[t][s] = rs;
#pragma unroll
            for (int r = 0; r < R; r++) red[t][r] += rs * simd_sum(acc[t][r]);
        }}
    }}

    if (lane == 0) {{
#pragma unroll
        for (int t = 0; t < NT; t++) {{
#pragma unroll
            for (int r = 0; r < R; r++) {{
                int row = row0 + r;
                if (row < N) {{
                    float v = red[t][r] / float(HC);
                    aux[t * AUXW + row] = row < LR ? q4_silu(v) : 2.0f * q4_sigmoid(v);
                }}
            }}
            if (sg == 0) {{
#pragma unroll
                for (int s = 0; s < HC; s++) aux[t * AUXW + NPAD + s] = rr[t][s];
            }}
        }}
    }}
"""


def _hc_up_source() -> str:
    hval = "float(h[t * KD + row])"
    return _IDS + f"""
    constexpr int RN = 2;                // outputs per simdgroup (x HC weight rows each)
    constexpr int KD = HC * D;
    constexpr int NPAD = (N + 3) / 4 * 4;
    constexpr int AUXW = NPAD + HC;
    const int n0 = sg * RN;
    if (n0 >= D) return;
    const int g = lane / 8;              // 64-wide quantization group of this lane's 8 values

    float lv[NT][8];
    float ls[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {{
        ls[t] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) {{
            lv[t][i] = aux[t * AUXW + lane * 8 + i];
            ls[t] += lv[t][i];
        }}
    }}

    float outv[NT][RN];
#pragma unroll
    for (int j = 0; j < RN; j++) {{
#pragma unroll
        for (int t = 0; t < NT; t++) outv[t][j] = 0.0f;
#pragma unroll
        for (int s = 0; s < HC; s++) {{
            const int row = s * D + n0 + j;
            const device uint32_t* p = w + size_t(row) * (LR / 4) + lane * 2;
            uint32_t q0 = p[0];
            uint32_t q1 = p[1];
            float wq[8];
#pragma unroll
            for (int i = 0; i < 4; i++) {{
                wq[i] = float((q0 >> (8 * i)) & 0xffu);
                wq[4 + i] = float((q1 >> (8 * i)) & 0xffu);
            }}
            float sc = float(scales[row * (LR / 64) + g]);
            float bi = float(biases[row * (LR / 64) + g]);
#pragma unroll
            for (int t = 0; t < NT; t++) {{
                float d = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) d = fma(lv[t][i], wq[i], d);
                float tot = simd_sum(sc * d + bi * ls[t]);
                if (lane == 0) {{
                    float hv = {hval};
                    outv[t][j] += q4_sigmoid(tot) * hv * aux[t * AUXW + NPAD + s] * float(wt[row]);
                }}
            }}
        }}
    }}
    if (lane == 0) {{
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int j = 0; j < RN; j++) mixed[t * D + n0 + j] = static_cast<T>(outv[t][j] / float(HC));
    }}
"""


def hc_mix(h: mx.array, wt: mx.array, down, up, *, n_rows: int, lowrank: int = 256, hc: int = 4,
           eps: float = 1e-6):
    """One ``GatedResidual`` for ``h`` [T, hc*d] (bf16).

    ``down`` / ``up`` are (weight, scales, biases) of the two 8-bit, group 64
    quantized linears; ``n_rows`` is the down matrix's row count (lowrank, plus
    hc inject rows when the mixer combines).

    Returns ``(mixed [T, d] bf16, aux [T, n_pad + hc] f32)``;
    ``aux[:, lowrank:lowrank + hc]`` is the inject (``2 * sigmoid``) when the
    mixer combines.
    """
    T, KD = h.shape
    d = KD // hc
    n_pad = (n_rows + 3) // 4 * 4
    tmpl = [("T", h.dtype), ("NT", T), ("N", n_rows), ("LR", lowrank), ("HC", hc), ("D", d), ("NSG", 2)]
    (aux,) = _kernel("hc_down", ["h", "wt", "w", "scales", "biases"], ["aux"], _hc_down_source(eps))(
        inputs=[h, wt] + list(down), template=tmpl, output_shapes=[(T, n_pad + hc)],
        output_dtypes=[mx.float32], **_grid(n_pad // 4))
    (mixed,) = _kernel("hc_up", ["h", "wt", "aux", "w", "scales", "biases"], ["mixed"], _hc_up_source())(
        inputs=[h, wt, aux] + list(up), template=tmpl, output_shapes=[(T, d)], output_dtypes=[h.dtype],
        **_grid(d // 2))
    return mixed, aux


_INJECT = """
    const uint i = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint s = i / D;
    hn[t * HC * D + i] = static_cast<T>(
        fma(float(o[t * D + i - s * D]), aux[t * AUXW + LR + s], float(h[t * HC * D + i])));
"""


def hc_inject(h: mx.array, o: mx.array, aux: mx.array, *, lowrank: int = 256, hc: int = 4) -> mx.array:
    """``h + o[..., None, :] * inject[..., None]`` with the inject of ``hc_mix``'s ``aux``."""
    T, KD = h.shape
    (hn,) = _kernel("hc_inject", ["h", "o", "aux"], ["hn"], _INJECT)(
        inputs=[h, o, aux], template=[("T", h.dtype), ("D", KD // hc), ("HC", hc), ("LR", lowrank),
                                      ("AUXW", aux.shape[1])],
        grid=(KD, T, 1), threadgroup=(256, 1, 1), output_shapes=[(T, KD)], output_dtypes=[h.dtype])
    return hn


# ------------------------------------------------------------------ gated delta
def _gdn_mid_source(eps_norm: float, inv_scale: float) -> str:
    return _IDS + f"""
    constexpr float EPSN = {eps_norm!r}f;
    constexpr float INV = {inv_scale!r}f;
    constexpr int CH = 128;               // channels per head
    constexpr int NCHUNK = CD / CH;
    constexpr int PER = NCHUNK + 1;       // + one simdgroup for g / beta
    const int t = sg / PER;
    const int c = sg % PER;
    if (t >= NT) return;
    if (c == NCHUNK) {{
        if (lane < HV) {{
            float av = float(static_cast<T>(float(a[t * HV + lane]) + float(dt_bias[lane])));
            float sp = metal::max(av, 0.0f) + metal::precise::log(1.0f + metal::precise::exp(-metal::abs(av)));
            sp = float(static_cast<T>(sp));
            g[t * HV + lane] = metal::precise::exp(-metal::precise::exp(float(A_log[lane])) * sp);
            beta[t * HV + lane] = static_cast<T>(q4_sigmoid(float(b[t * HV + lane])));
        }}
        return;
    }}
    const int ch0 = c * CH + int(lane) * 4;
    float y[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {{
        const int ch = ch0 + i;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < KS; j++) {{
            const int row = t + j;        // row of [conv_state (KS - 1 rows); qkv (NT rows)]
            T val = row < KS - 1 ? conv_state[row * CD + ch] : qkv[(row - (KS - 1)) * CD + ch];
            acc = fma(float(convw[ch * KS + j]), float(val), acc);
            if (t == NT - 1 && j >= 1) conv_new[(j - 1) * CD + ch] = val;
        }}
        y[i] = q4_silu(acc);
        ss = fma(y[i], y[i], ss);
    }}
    if (c < 2 * HK) {{
        float r = metal::precise::rsqrt(simd_sum(ss) / float(CH) + EPSN);
        if (c < HK) {{
#pragma unroll
            for (int i = 0; i < 4; i++) q[(t * HK + c) * CH + lane * 4 + i] = static_cast<T>(y[i] * r * (INV * INV));
        }} else {{
#pragma unroll
            for (int i = 0; i < 4; i++) k[(t * HK + c - HK) * CH + lane * 4 + i] = static_cast<T>(y[i] * r * INV);
        }}
    }} else {{
#pragma unroll
        for (int i = 0; i < 4; i++) v[(t * HV + c - 2 * HK) * CH + lane * 4 + i] = static_cast<T>(y[i]);
    }}
"""


def gdn_mid(qkv, a, b, conv_state, convw, A_log, dt_bias, *, n_k: int = 16, n_v: int = 32, dk: int = 128):
    """Conv + silu + q/k L2 norm + g / beta of a gated-delta layer.

    ``qkv`` [T, conv_dim], ``a`` / ``b`` [T, n_v], ``conv_state`` [ks - 1, conv_dim],
    ``convw`` [conv_dim, ks] (any shape, row-major). Returns ``q, k`` [1, T, n_k, dk],
    ``v`` [1, T, n_v, dk], ``g`` (f32), ``beta`` [1, T, n_v] and the new conv window
    [1, ks - 1, conv_dim].
    """
    T, CD = qkv.shape
    ks = conv_state.shape[0] + 1
    assert dk == 128 and n_v == 32 and CD == (2 * n_k + n_v) * dk
    inv = dk ** -0.5
    src = _gdn_mid_source(1e-6 * inv * inv, inv)
    dt = qkv.dtype
    return _kernel("gdn_mid", ["qkv", "a", "b", "conv_state", "convw", "A_log", "dt_bias"],
                   ["q", "k", "v", "g", "beta", "conv_new"], src)(
        inputs=[qkv, a, b, conv_state, convw, A_log, dt_bias],
        template=[("T", dt), ("NT", T), ("CD", CD), ("KS", ks), ("HK", n_k), ("HV", n_v), ("NSG", 1)],
        output_shapes=[(1, T, n_k, dk), (1, T, n_k, dk), (1, T, n_v, dk), (1, T, n_v), (1, T, n_v),
                       (1, ks - 1, CD)],
        output_dtypes=[dt, dt, dt, mx.float32, dt, dt], **_grid(T * (CD // 128 + 1), 1))


def _gdn_post_source(eps: float, act: str) -> str:
    gate = "q4_sigmoid(zv)" if act == "sigmoid" else "q4_silu(zv)"
    return _IDS + f"""
    constexpr float EPS = {eps!r}f;
    if (sg >= NT * HV) return;
    float yv[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {{
        yv[i] = float(y[sg * DV + lane * 4 + i]);
        ss = fma(yv[i], yv[i], ss);
    }}
    float r = metal::precise::rsqrt(simd_sum(ss) / float(DV) + EPS);
#pragma unroll
    for (int i = 0; i < 4; i++) {{
        float zv = float(z[sg * DV + lane * 4 + i]);
        u[sg * DV + lane * 4 + i] = static_cast<T>(yv[i] * r * float(nw[lane * 4 + i]) * {gate});
    }}
"""


def gdn_post(y, z, nw, *, eps: float = 1e-6, act: str = "silu"):
    """``RMSNormGated``: ``rms_norm(y) * nw * act(z)`` per value head. ``y`` [.., T, n_v, 128]."""
    T, HV, DV = y.shape[-3:]
    assert DV == 128
    (u,) = _kernel("gdn_post", ["y", "z", "nw"], ["u"], _gdn_post_source(eps, act))(
        inputs=[y, z, nw], template=[("T", y.dtype), ("NT", T), ("HV", HV), ("DV", DV), ("NSG", 1)],
        output_shapes=[(1, T, HV * DV)], output_dtypes=[y.dtype], **_grid(T * HV, 1))
    return u


# ------------------------------------------------------------------------- MoE
_Q8 = """
                uint32_t q0 = p[0];
                uint32_t q1 = p[1];
                float wq[8];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    wq[i] = float((q0 >> (8 * i)) & 0xffu);
                    wq[4 + i] = float((q1 >> (8 * i)) & 0xffu);
                }
"""

_MOE_IN = _IDS + """
    constexpr int V = 8;
    constexpr int BLOCK = 32 * V;
    constexpr int NB = D / BLOCK;
    constexpr int NR_SG = E / 4;          // router: 4 rows per simdgroup
    constexpr int NS_SG = SH / 2;         // shared expert: gate + up rows of 2 hidden units
    float red[NT][4];
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int r = 0; r < 4; r++) red[t][r] = 0.0f;

    if (sg < NR_SG) {
        const int row0 = sg * 4;
        for (int blk = 0; blk < NB; blk++) {
            const int k = blk * BLOCK + int(lane) * V;
            float xv[NT][V];
#pragma unroll
            for (int t = 0; t < NT; t++)
#pragma unroll
                for (int i = 0; i < V; i++) xv[t][i] = float(x[t * D + k + i]);
#pragma unroll
            for (int r = 0; r < 4; r++) {
#pragma unroll
                for (int i = 0; i < V; i++) {
                    float wv = float(rw[(row0 + r) * D + k + i]);
#pragma unroll
                    for (int t = 0; t < NT; t++) red[t][r] = fma(xv[t][i], wv, red[t][r]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int r = 0; r < 4; r++) {
                float v = simd_sum(red[t][r]);
                if (lane == 0) logits[t * E + row0 + r] = v;
            }
    } else if (sg < NR_SG + NS_SG) {
        const int j0 = (sg - NR_SG) * 2;
        for (int blk = 0; blk < NB; blk++) {
            const int k = blk * BLOCK + int(lane) * V;
            const int g = k / GSS;
            float xv[NT][V];
            float xs[NT];
#pragma unroll
            for (int t = 0; t < NT; t++) {
                xs[t] = 0.0f;
#pragma unroll
                for (int i = 0; i < V; i++) {
                    xv[t][i] = float(x[t * D + k + i]);
                    xs[t] += xv[t][i];
                }
            }
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const int row = j0 + (r & 1);
                const device uint32_t* p = (r < 2 ? gw : uw) + row * (D / 4) + k / 4;
                float sc = float((r < 2 ? gs : us)[row * (D / GSS) + g]);
                float bi = float((r < 2 ? gb : ub)[row * (D / GSS) + g]);
""" + _Q8 + """
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < V; i++) d = fma(xv[t][i], wq[i], d);
                    red[t][r] += sc * d + bi * xs[t];
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            float g0 = simd_sum(red[t][0]);
            float g1 = simd_sum(red[t][1]);
            float u0 = simd_sum(red[t][2]);
            float u1 = simd_sum(red[t][3]);
            if (lane == 0) {
                sh[t * SH + j0] = q4_silu(g0) * u0;
                sh[t * SH + j0 + 1] = q4_silu(g1) * u1;
            }
        }
    } else if (sg == NR_SG + NS_SG) {
        for (int blk = 0; blk < NB; blk++) {
            const int k = blk * BLOCK + int(lane) * V;
            const device uint32_t* p = sw + k / 4;
            float sc = float(ss[k / 64]);
            float bi = float(sb[k / 64]);
""" + _Q8 + """
#pragma unroll
            for (int t = 0; t < NT; t++) {
                float d = 0.0f;
                float xs = 0.0f;
#pragma unroll
                for (int i = 0; i < V; i++) {
                    float xv = float(x[t * D + k + i]);
                    d = fma(xv, wq[i], d);
                    xs += xv;
                }
                red[t][0] += sc * d + bi * xs;
            }
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            float v = simd_sum(red[t][0]);
            if (lane == 0) sgt[t] = q4_sigmoid(v);
        }
    }
"""


def moe_in(x, router_w, sh_gate, sh_up, sh_sgate, *, shared_group: int = 128):
    """Router logits, the shared expert's hidden activation and its gate, in one pass.

    ``x`` [T, d] bf16; ``router_w`` [E, d] bf16; ``sh_gate`` / ``sh_up`` 8-bit
    (weight, scales, biases) [SH, d]; ``sh_sgate`` 8-bit group 64 [1, d].
    Returns ``logits`` [T, E], ``sh`` [T, SH] = silu(gate x) * (up x), ``sgt`` [T]
    = sigmoid(shared_expert_gate x), all f32.
    """
    T, D = x.shape
    E = router_w.shape[0]
    SH = sh_gate[0].shape[0]
    return _kernel("moe_in", ["x", "rw", "gw", "gs", "gb", "uw", "us", "ub", "sw", "ss", "sb"],
                   ["logits", "sh", "sgt"], _MOE_IN)(
        inputs=[x, router_w, *sh_gate, *sh_up, *sh_sgate],
        template=[("NT", T), ("D", D), ("E", E), ("SH", SH), ("GSS", shared_group), ("NSG", 2)],
        output_shapes=[(T, E), (T, SH), (T,)], output_dtypes=[mx.float32] * 3,
        **_grid(E // 4 + SH // 2 + 1))


_MOE_ROUTE = _IDS + """
    constexpr int R = E / 32;
    const int t = sg;
    if (t >= NT) return;
    float val[R];
#pragma unroll
    for (int i = 0; i < R; i++) val[i] = logits[t * E + lane + 32 * i];
    float sel[K];
#pragma unroll
    for (int k = 0; k < K; k++) {
        float best = -INFINITY;
        int be = E;
#pragma unroll
        for (int i = 0; i < R; i++) {
            if (val[i] > best) {
                best = val[i];
                be = int(lane) + 32 * i;
            }
        }
        float top = simd_max(best);
        int winner = simd_min(best == top ? be : E);
#pragma unroll
        for (int i = 0; i < R; i++) {
            if (int(lane) + 32 * i == winner) val[i] = -INFINITY;
        }
        sel[k] = top;
        if (lane == 0) idx[t * K + k] = winner;
    }
    const float top0 = sel[0];
    float total = 0.0f;
#pragma unroll
    for (int k = 0; k < K; k++) {
        sel[k] = metal::precise::exp(sel[k] - top0);
        total += sel[k];
    }
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < K; k++) wts[t * K + k] = sel[k] / total;
    }
"""


def moe_route(logits, top_k: int = 8):
    """Top-k experts (descending logit) and the softmax of their logits."""
    T, E = logits.shape
    return _kernel("moe_route", ["logits"], ["idx", "wts"], _MOE_ROUTE)(
        inputs=[logits], template=[("NT", T), ("E", E), ("K", top_k), ("NSG", 1)],
        output_shapes=[(T, top_k), (T, top_k)], output_dtypes=[mx.uint32, mx.float32], **_grid(T, 1))


_Q4 = """
                uint32_t q0 = p[0];
                uint32_t q1 = p[1];
                float wq[16];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    wq[i] = float((q0 >> (4 * i)) & 0xfu);
                    wq[8 + i] = float((q1 >> (4 * i)) & 0xfu);
                }
"""

_MOE_EXPERT_IN = _IDS + """
    constexpr int V = 16;                 // 4-bit values per lane per block (2 words)
    constexpr int BLOCK = 32 * V;
    constexpr int NB = D / BLOCK;
    constexpr int PER = HID / 2;          // simdgroups per (token, expert): 2 hidden units each
    const int te = sg / PER;              // token * K + slot
    if (te >= NT * K) return;
    const int t = te / K;
    const int j0 = (sg % PER) * 2;
    const size_t ex = idx[te];
    float red[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = 0; blk < NB; blk++) {
        const int k = blk * BLOCK + int(lane) * V;
        const int g = k / 64;
        float xv[V];
        float xs = 0.0f;
#pragma unroll
        for (int i = 0; i < V; i++) {
            xv[i] = float(x[t * D + k + i]);
            xs += xv[i];
        }
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const size_t row = ex * HID + j0 + (r & 1);
            const device uint32_t* p = (r < 2 ? gw : uw) + row * (D / 8) + k / 8;
            float sc = float((r < 2 ? gs : us)[row * (D / 64) + g]);
            float bi = float((r < 2 ? gb : ub)[row * (D / 64) + g]);
""" + _Q4.replace("\n                ", "\n            ") + """
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < V; i++) d = fma(xv[i], wq[i], d);
            red[r] += sc * d + bi * xs;
        }
    }
    float g0 = simd_sum(red[0]);
    float g1 = simd_sum(red[1]);
    float u0 = simd_sum(red[2]);
    float u1 = simd_sum(red[3]);
    if (lane == 0) {
        hid[te * HID + j0] = q4_silu(g0) * u0;
        hid[te * HID + j0 + 1] = q4_silu(g1) * u1;
    }
"""


def moe_expert_in(x, idx, ex_gate, ex_up):
    """``silu(gate_e x) * (up_e x)`` for each routed expert: [T, K, HID] f32.

    ``ex_gate`` / ``ex_up``: 4-bit group 64 (weight [E, HID, d / 8], scales, biases).
    """
    T, D = x.shape
    K = idx.shape[1]
    HID = ex_gate[0].shape[1]
    (hid,) = _kernel("moe_expert_in", ["x", "idx", "gw", "gs", "gb", "uw", "us", "ub"], ["hid"], _MOE_EXPERT_IN)(
        inputs=[x, idx, *ex_gate, *ex_up],
        template=[("NT", T), ("D", D), ("K", K), ("HID", HID), ("NSG", 2)],
        output_shapes=[(T, K, HID)], output_dtypes=[mx.float32], **_grid(T * K * HID // 2))
    return hid


_MOE_OUT = _IDS + """
    constexpr int R = 4;                  // output features per simdgroup
    constexpr int V = HID / 32;           // hidden values per lane (16)
    const int n0 = sg * R;
    if (n0 >= D) return;
    float acc[NT][R];
#pragma unroll
    for (int t = 0; t < NT; t++) {
#pragma unroll
        for (int r = 0; r < R; r++) acc[t][r] = 0.0f;
        for (int e = 0; e < K; e++) {
            const size_t ex = idx[t * K + e];
            const float wgt = wts[t * K + e];
            float hv[V];
            float hs = 0.0f;
#pragma unroll
            for (int i = 0; i < V; i++) {
                hv[i] = hid[(t * K + e) * HID + lane * V + i];
                hs += hv[i];
            }
            const int g = lane * V / 64;
#pragma unroll
            for (int r = 0; r < R; r++) {
                const size_t row = ex * D + n0 + r;
                const device uint32_t* p = dw + row * (HID / 8) + lane * 2;
                float sc = float(ds[row * (HID / 64) + g]);
                float bi = float(db[row * (HID / 64) + g]);
""" + _Q4 + """
                float d = 0.0f;
#pragma unroll
                for (int i = 0; i < V; i++) d = fma(hv[i], wq[i], d);
                acc[t][r] += wgt * (sc * d + bi * hs);
            }
        }
        // shared expert: 8-bit, V bytes per lane
        float sv[V];
        float ssum = 0.0f;
#pragma unroll
        for (int i = 0; i < V; i++) {
            sv[i] = sh[t * SH + lane * V + i];
            ssum += sv[i];
        }
        const float sg_t = sgt[t];
        const int g = lane * V / GSS;
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int row = n0 + r;
            const device uint32_t* p = sdw + row * (SH / 4) + lane * (V / 4);
            float sc = float(sds[row * (SH / GSS) + g]);
            float bi = float(sdb[row * (SH / GSS) + g]);
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < V / 4; j++) {
                uint32_t qw = p[j];
#pragma unroll
                for (int i = 0; i < 4; i++) d = fma(sv[4 * j + i], float((qw >> (8 * i)) & 0xffu), d);
            }
            acc[t][r] += sg_t * (sc * d + bi * ssum);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            float o = simd_sum(acc[t][r]);
            if (lane == 0) {
                const int n = n0 + r;
#pragma unroll
                for (int s = 0; s < HC; s++)
                    hn[(t * HC + s) * D + n] = static_cast<T>(
                        fma(o, aux[t * AUXW + LR + s], float(h[(t * HC + s) * D + n])));
            }
        }
    }
"""


def moe_out(hid, wts, idx, sh, sgt, ex_down, sh_down, h, aux, *, shared_group: int = 128,
            lowrank: int = 256, hc: int = 4):
    """Expert and shared down projections, mixed, and injected into the streams.

    ``o = sum_e wts_e * (down_e hid_e) + sgt * (shared_down sh)``; returns
    ``h + o[..., None, :] * inject[..., None]`` [T, hc * d] with the inject of ``aux``.
    """
    T, K, HID = hid.shape
    KD = h.shape[1]
    D = KD // hc
    SH = sh.shape[1]
    assert HID == 512 and SH == 512
    (hn,) = _kernel("moe_out", ["hid", "wts", "idx", "sh", "sgt", "dw", "ds", "db", "sdw", "sds", "sdb", "h", "aux"],
                    ["hn"], _MOE_OUT)(
        inputs=[hid, wts, idx, sh, sgt, *ex_down, *sh_down, h, aux],
        template=[("T", h.dtype), ("NT", T), ("D", D), ("K", K), ("HID", HID), ("SH", SH),
                  ("GSS", shared_group), ("HC", hc), ("LR", lowrank), ("AUXW", aux.shape[1]), ("NSG", 2)],
        output_shapes=[(T, KD)], output_dtypes=[h.dtype], **_grid(D // 4))
    return hn


# ================================================================ v2 kernels
# Fewer dependent stages (each costs ~3-6 us of GPU latency on top of its
# work) and more simdgroups in flight for the short matrices.
def _hc_down2_source(eps: float) -> str:
    return f"""
    constexpr float EPS = {eps!r}f;
    constexpr int V = 8;
    constexpr int BLOCK = 32 * V;
    constexpr int R = 4;                  // weight rows per row group
    constexpr int KD = HC * D;
    constexpr int KG = KD / 64;
    constexpr int KPS = KP / HC;          // simdgroups per stream
    constexpr int SPAN = D / KPS;         // k range of one simdgroup
    constexpr int NPAD = (N + R - 1) / R * R;
    constexpr int AUXW = NPAD + HC;
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const int row0 = int(threadgroup_position_in_grid.y) * R;
    const int kbase = int(sgi) * SPAN;

    float acc[NT][R];
    float ss[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {{
        ss[t] = 0.0f;
#pragma unroll
        for (int r = 0; r < R; r++) acc[t][r] = 0.0f;
    }}
    for (int blk = 0; blk < SPAN / BLOCK; blk++) {{
        const int k = kbase + blk * BLOCK + int(lane) * V;
        const int g = k / 64;
        float wq[R][V];
        float sc[R];
        float bi[R];
#pragma unroll
        for (int r = 0; r < R; r++) {{
            const int row = min(row0 + r, N - 1);
            const device uint32_t* p = w + size_t(row) * (KD / 4) + k / 4;
            uint32_t q0 = p[0];
            uint32_t q1 = p[1];
#pragma unroll
            for (int i = 0; i < 4; i++) {{
                wq[r][i] = float((q0 >> (8 * i)) & 0xffu);
                wq[r][4 + i] = float((q1 >> (8 * i)) & 0xffu);
            }}
            sc[r] = float(scales[row * KG + g]);
            bi[r] = float(biases[row * KG + g]);
        }}
        float wtv[V];
#pragma unroll
        for (int i = 0; i < V; i++) wtv[i] = float(wt[k + i]);
#pragma unroll
        for (int t = 0; t < NT; t++) {{
            float xv[V];
            float xs = 0.0f;
#pragma unroll
            for (int i = 0; i < V; i++) {{
                float hv = float(h[t * KD + k + i]);
                ss[t] = fma(hv, hv, ss[t]);
                xv[i] = hv * wtv[i];
                xs += xv[i];
            }}
#pragma unroll
            for (int r = 0; r < R; r++) {{
                float d = 0.0f;
#pragma unroll
                for (int i = 0; i < V; i++) d = fma(xv[i], wq[r][i], d);
                acc[t][r] += sc[r] * d + bi[r] * xs;
            }}
        }}
    }}
    threadgroup float part[KP][NT][R + 1];
#pragma unroll
    for (int t = 0; t < NT; t++) {{
#pragma unroll
        for (int r = 0; r < R; r++) {{
            float v = simd_sum(acc[t][r]);
            if (lane == 0) part[sgi][t][r] = v;
        }}
        float v = simd_sum(ss[t]);
        if (lane == 0) part[sgi][t][R] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi != 0 || lane != 0) return;
#pragma unroll
    for (int t = 0; t < NT; t++) {{
        float red[R];
#pragma unroll
        for (int r = 0; r < R; r++) red[r] = 0.0f;
#pragma unroll
        for (int s = 0; s < HC; s++) {{
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < KPS; j++) sq += part[s * KPS + j][t][R];
            float rs = metal::precise::rsqrt(sq / float(D) + EPS);
            if (row0 == 0) aux[t * AUXW + NPAD + s] = rs;
#pragma unroll
            for (int r = 0; r < R; r++) {{
                float a = 0.0f;
#pragma unroll
                for (int j = 0; j < KPS; j++) a += part[s * KPS + j][t][r];
                red[r] += rs * a;
            }}
        }}
#pragma unroll
        for (int r = 0; r < R; r++) {{
            int row = row0 + r;
            if (row < N) {{
                float v = red[r] / float(HC);
                aux[t * AUXW + row] = row < LR ? q4_silu(v) : 2.0f * q4_sigmoid(v);
            }}
        }}
    }}
"""


_HC_UP2 = """
    constexpr int KD = HC * D;
    constexpr int NPAD = (N + 3) / 4 * 4;
    constexpr int AUXW = NPAD + HC;
    constexpr int KL = 32 / HC;           // lanes per weight row (one row per stream)
    constexpr int VL = LR / KL;           // values per lane
    const uint lane = thread_index_in_simdgroup;
    const int n = int(threadgroup_position_in_grid.y) * NSG + int(simdgroup_index_in_threadgroup);
    if (n >= D) return;
    const int s = lane / KL;
    const int kl = lane % KL;
    const int row = s * D + n;
    const device uint32_t* p = w + size_t(row) * (LR / 4) + kl * (VL / 4);
    const float sc = float(scales[row * (LR / 64) + kl * VL / 64]);
    const float bi = float(biases[row * (LR / 64) + kl * VL / 64]);
    float d[NT];
    float xs[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
        d[t] = 0.0f;
        xs[t] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < VL / 4; j++) {
        uint32_t qw = p[j];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float wv = float((qw >> (8 * i)) & 0xffu);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                float lv = aux[t * AUXW + kl * VL + j * 4 + i];
                d[t] = fma(lv, wv, d[t]);
                xs[t] += lv;
            }
        }
    }
    const float wtv = float(wt[row]);
#pragma unroll
    for (int t = 0; t < NT; t++) {
        float tot = sc * d[t] + bi * xs[t];
#pragma unroll
        for (int m = 1; m < KL; m *= 2) tot += simd_shuffle_xor(tot, ushort(m));
        float val = q4_sigmoid(tot) * float(h[t * KD + row]) * aux[t * AUXW + NPAD + s] * wtv;
#pragma unroll
        for (int m = KL; m < 32; m *= 2) val += simd_shuffle_xor(val, ushort(m));
        if (lane == 0) mixed[t * D + n] = static_cast<T>(val / float(HC));
    }
"""


def hc_mix2(h: mx.array, wt: mx.array, down, up, *, n_rows: int, lowrank: int = 256, hc: int = 4,
            eps: float = 1e-6, kp: int = 8):
    """``hc_mix`` with the down matvec split over ``kp`` simdgroups per row group
    and one simdgroup per output feature in the up matvec."""
    T, KD = h.shape
    d = KD // hc
    assert hc == 4 and lowrank == 256 and kp % hc == 0
    n_pad = (n_rows + 3) // 4 * 4
    tmpl = [("T", h.dtype), ("NT", T), ("N", n_rows), ("LR", lowrank), ("HC", hc), ("D", d)]
    (aux,) = _kernel("hc_down2", ["h", "wt", "w", "scales", "biases"], ["aux"], _hc_down2_source(eps))(
        inputs=[h, wt] + list(down), template=tmpl + [("KP", kp)], output_shapes=[(T, n_pad + hc)],
        output_dtypes=[mx.float32], grid=(32, kp * (n_pad // 4), 1), threadgroup=(32, kp, 1))
    (mixed,) = _kernel("hc_up2", ["h", "wt", "aux", "w", "scales", "biases"], ["mixed"], _HC_UP2)(
        inputs=[h, wt, aux] + list(up), template=tmpl + [("NSG", 2)], output_shapes=[(T, d)],
        output_dtypes=[h.dtype], **_grid(d))
    return mixed, aux


def _gdn_in_source(eps_norm: float, inv_scale: float, replay: bool) -> str:
    # CS(row): row of the conv window in front of this pass's tokens. With a
    # deferred rollback that is rows nk.. of [conv_state; pqkv], the window and
    # projections of the previous pass, of which nk tokens were kept.
    if replay:
        cs = ("(nkv + (ROW) < KS - 1 ? conv_state[min(nkv + (ROW), KS - 2) * CD + ch]"
              " : pqkv[max(nkv + (ROW) - (KS - 1), 0) * CD + ch])")
        mid = """
#pragma unroll
            for (int j = 0; j < KS - 1; j++) conv_mid[j * CD + ch] = CS(j);"""
    else:
        cs, mid = "conv_state[(ROW) * CD + ch]", ""
    cs = cs.replace("(ROW)", "(row_)")
    return f"""
#define CS(row_) {cs}
    {"const int nkv = int(nk[0]);" if replay else ""}

    constexpr float EPSN = {eps_norm!r}f;
    constexpr float INV = {inv_scale!r}f;
    constexpr int V = 8;
    constexpr int BLOCK = 32 * V;
    constexpr int R = 4;                  // weight rows (channels) per simdgroup
    constexpr int CH = 128;               // channels per head = one threadgroup
    constexpr int NCHUNK = CD / CH;
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const int c = threadgroup_position_in_grid.y;      // head chunk, or NCHUNK for the a / b rows
    const bool ab = c == NCHUNK;
    // rows of this simdgroup: channels of qkv, or 4 rows of a (sgi < HV / 4) / b
    const int row0 = ab ? (int(sgi) % (HV / R)) * R : c * CH + int(sgi) * R;
    const bool is_b = ab && sgi >= HV / R;
    const bool idle = ab && sgi >= 2 * (HV / R);
    const device uint32_t* wp = ab ? (is_b ? bw : aw) : w;
    const device T* sp = ab ? (is_b ? bs : as_) : scales;
    const device T* bp = ab ? (is_b ? bb : ab_) : biases;

    float red[NT][R];
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int r = 0; r < R; r++) red[t][r] = 0.0f;
    if (!idle) {{
        for (int blk = 0; blk < D / BLOCK; blk++) {{
            const int kk = blk * BLOCK + int(lane) * V;
            const int grp = kk / 64;
            float xv[NT][V];
            float xs[NT];
#pragma unroll
            for (int t = 0; t < NT; t++) {{
                xs[t] = 0.0f;
#pragma unroll
                for (int i = 0; i < V; i++) {{
                    xv[t][i] = float(x[t * D + kk + i]);
                    xs[t] += xv[t][i];
                }}
            }}
#pragma unroll
            for (int r = 0; r < R; r++) {{
                const device uint32_t* p = wp + size_t(row0 + r) * (D / 4) + kk / 4;
                uint32_t q0 = p[0];
                uint32_t q1 = p[1];
                float wq[V];
#pragma unroll
                for (int i = 0; i < 4; i++) {{
                    wq[i] = float((q0 >> (8 * i)) & 0xffu);
                    wq[4 + i] = float((q1 >> (8 * i)) & 0xffu);
                }}
                float sc = float(sp[(row0 + r) * (D / 64) + grp]);
                float bi = float(bp[(row0 + r) * (D / 64) + grp]);
#pragma unroll
                for (int t = 0; t < NT; t++) {{
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < V; i++) d = fma(xv[t][i], wq[i], d);
                    red[t][r] += sc * d + bi * xs[t];
                }}
            }}
        }}
    }}
    // the projections, rounded to the stored type as a separate matvec would
    float pv[NT][R];
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int r = 0; r < R; r++) pv[t][r] = float(static_cast<T>(simd_sum(red[t][r])));

    if (ab) {{
        if (lane == 0 && !idle) {{
#pragma unroll
            for (int t = 0; t < NT; t++) {{
#pragma unroll
                for (int r = 0; r < R; r++) {{
                    const int hd = row0 + r;
                    if (is_b) {{
                        beta[t * HV + hd] = static_cast<T>(q4_sigmoid(pv[t][r]));
                    }} else {{
                        float av = float(static_cast<T>(pv[t][r] + float(dt_bias[hd])));
                        float sp_ = metal::max(av, 0.0f) + metal::precise::log(1.0f + metal::precise::exp(-metal::abs(av)));
                        sp_ = float(static_cast<T>(sp_));
                        g[t * HV + hd] = metal::precise::exp(-metal::precise::exp(float(A_log[hd])) * sp_);
                    }}
                }}
            }}
        }}
        return;
    }}

    // conv over time + silu for this simdgroup's channels (lane 0 holds everything)
    float sv[NT][R];
    float sq[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {{
        sq[t] = 0.0f;
#pragma unroll
        for (int r = 0; r < R; r++) {{
            const int ch = row0 + r;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < KS; j++) {{
                const int row = t + j;    // row of [conv_state (KS - 1 rows); qkv (NT rows)]
                float val = row < KS - 1 ? float(CS(row)) : pv[row - (KS - 1)][r];
                acc = fma(float(convw[ch * KS + j]), val, acc);
            }}
            sv[t][r] = q4_silu(acc);
            sq[t] = fma(sv[t][r], sv[t][r], sq[t]);
        }}
    }}
    if (lane == 0) {{
#pragma unroll
        for (int r = 0; r < R; r++) {{
            const int ch = row0 + r;
#pragma unroll
            for (int t = 0; t < NT; t++) qkv[t * CD + ch] = static_cast<T>(pv[t][r]);
#pragma unroll
            for (int j = 0; j < KS - 1; j++) {{
                const int row = NT + j;
                conv_new[j * CD + ch] = row < KS - 1 ? CS(row) : static_cast<T>(pv[row - (KS - 1)][r]);
            }}{mid}
        }}
    }}
    if (c < 2 * HK) {{
        threadgroup float part[NT][CH / R];
        if (lane == 0) {{
#pragma unroll
            for (int t = 0; t < NT; t++) part[t][sgi] = sq[t];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane != 0) return;
#pragma unroll
        for (int t = 0; t < NT; t++) {{
            float tot = 0.0f;
            for (int i = 0; i < CH / R; i++) tot += part[t][i];
            float rn = metal::precise::rsqrt(tot / float(CH) + EPSN);
#pragma unroll
            for (int r = 0; r < R; r++) {{
                const int e = int(sgi) * R + r;
                if (c < HK) q[(t * HK + c) * CH + e] = static_cast<T>(sv[t][r] * rn * (INV * INV));
                else k[(t * HK + c - HK) * CH + e] = static_cast<T>(sv[t][r] * rn * INV);
            }}
        }}
    }} else if (lane == 0) {{
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int r = 0; r < R; r++)
                v[(t * HV + c - 2 * HK) * CH + int(sgi) * R + r] = static_cast<T>(sv[t][r]);
    }}
"""


def gdn_in(x, qkv_w, a_w, b_w, conv_state, convw, A_log, dt_bias, *, n_k: int = 16, n_v: int = 32,
           dk: int = 128, replay=None):
    """The gated-delta layer up to the recurrence, from the mixed input ``x`` [T, d].

    One pass computes the qkv projection (8-bit group 64), the conv over time
    + silu, the q/k L2 norm (threadgroup = one head), and g / beta from the a /
    b projections. Returns ``q, k, v, g, beta`` as ``gdn_mid`` does, the new
    conv window [1, ks - 1, conv_dim] and the raw projection [T, conv_dim]
    (rollback rebuilds the conv window from it).

    ``replay = (pqkv, nk)`` folds a deferred rollback in: ``conv_state`` is the
    window in front of the previous pass, ``pqkv`` [Tp, conv_dim] its
    projections and ``nk`` (uint32 [1]) how many of its tokens were kept. The
    window in front of this pass is then also returned (last output).
    """
    T, D = x.shape
    CD = qkv_w[0].shape[0]
    ks = conv_state.shape[0] + 1
    assert dk == 128 and n_v == 32 and CD == (2 * n_k + n_v) * dk
    inv = dk ** -0.5
    dt = x.dtype
    ins = [x, *qkv_w, *a_w, *b_w, conv_state, convw, A_log, dt_bias]
    names = ["x", "w", "scales", "biases", "aw", "as_", "ab_", "bw", "bs", "bb", "conv_state", "convw", "A_log", "dt_bias"]
    outs = ["q", "k", "v", "g", "beta", "conv_new", "qkv"]
    shapes = [(1, T, n_k, dk), (1, T, n_k, dk), (1, T, n_v, dk), (1, T, n_v), (1, T, n_v), (1, ks - 1, CD), (T, CD)]
    dtypes = [dt, dt, dt, mx.float32, dt, dt, dt]
    tmpl = [("T", dt), ("NT", T), ("D", D), ("CD", CD), ("KS", ks), ("HK", n_k), ("HV", n_v)]
    if replay is not None:
        ins += list(replay)
        names += ["pqkv", "nk"]
        outs.append("conv_mid")
        shapes.append((1, ks - 1, CD))
        dtypes.append(dt)
    return _kernel("gdn_in" + ("_r" if replay is not None else ""), names, outs,
                   _gdn_in_source(1e-6 * inv * inv, inv, replay is not None))(
        inputs=ins, template=tmpl, grid=(32, 32 * (CD // 128 + 1), 1), threadgroup=(32, 32, 1),
        output_shapes=shapes, output_dtypes=dtypes)


def _gdn_rec_source(eps: float, act: str, replay: bool) -> str:
    # State update: the layout and arithmetic of mlx-lm's packed gated-delta
    # kernel (mlx_lm/kernels/gated_delta.py, 8 value rows per simdgroup, 4 lanes
    # per row), so a rollback replay with that kernel gives the same state.
    gate = "q4_sigmoid(zv)" if act == "sigmoid" else "q4_silu(zv)"
    # Deferred rollback: first redo the state update of the nk kept tokens of
    # the previous pass (same arithmetic, no output), and store that state.
    rep = """
    {
        auto pk_ = pk + hk_idx * Dk + lane_in_row * values_per_lane;
        const int nkv = int(nk[0]);
        for (int t = 0; t < nkv; ++t) {
            float gt = pg[t * Hv + hv_idx];
            float pp[partials_per_lane];
            for (int pb = 0; pb < partials_per_lane; ++pb) {
                float acc = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    int e = pb * 4 + i;
                    state[e] = state[e] * gt;
                    acc += state[e] * static_cast<float>(pk_[e]);
                }
                pp[pb] = acc;
            }
            float kv_mem = ((pp[0] + pp[1]) + (pp[2] + pp[3])) + ((pp[4] + pp[5]) + (pp[6] + pp[7]));
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            auto delta = (static_cast<float>(pv[(t * Hv + hv_idx) * Dv + dv_idx]) - kv_mem)
                * static_cast<float>(pbeta[t * Hv + hv_idx]);
            for (int i = 0; i < values_per_lane; ++i) state[i] = state[i] + static_cast<float>(pk_[i]) * delta;
            pk_ += Hk * Dk;
        }
        auto m_state = state_mid + (hv_idx * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        for (int i = 0; i < values_per_lane; ++i) m_state[i] = state[i];
    }
""" if replay else ""
    return f"""
    constexpr float EPS = {eps!r}f;
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = Dk / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    constexpr int NSGH = Dv / rows_per_simdgroup;      // simdgroups per value head (one threadgroup)

    const int hv_idx = threadgroup_position_in_grid.y;
    const int hk_idx = hv_idx / (Hv / Hk);
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const int row_in_simdgroup = lane / lanes_per_row;
    const int lane_in_row = lane & (lanes_per_row - 1);
    const int dv_idx = int(sgi) * rows_per_simdgroup + row_in_simdgroup;

    auto q_ = q + hk_idx * Dk + lane_in_row * values_per_lane;
    auto k_ = k + hk_idx * Dk + lane_in_row * values_per_lane;
    auto v_ = v + hv_idx * Dv;
    auto i_state = state_in + (hv_idx * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    auto o_state = state_out + (hv_idx * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) state[i] = i_state[i];

{rep}
    threadgroup float part[NT][NSGH];
    const float nwv = float(nw[dv_idx]);
    for (int t = 0; t < NT; ++t) {{
        float gt = g[t * Hv + hv_idx];
        float pp[partials_per_lane];
        for (int pb = 0; pb < partials_per_lane; ++pb) {{
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {{
                int e = pb * 4 + i;
                state[e] = state[e] * gt;
                acc += state[e] * static_cast<float>(k_[e]);
            }}
            pp[pb] = acc;
        }}
        float kv_mem = ((pp[0] + pp[1]) + (pp[2] + pp[3])) + ((pp[4] + pp[5]) + (pp[6] + pp[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta[t * Hv + hv_idx]);

        for (int pb = 0; pb < partials_per_lane; ++pb) {{
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {{
                int e = pb * 4 + i;
                state[e] = state[e] + static_cast<float>(k_[e]) * delta;
                acc += state[e] * static_cast<float>(q_[e]);
            }}
            pp[pb] = acc;
        }}
        float out = ((pp[0] + pp[1]) + (pp[2] + pp[3])) + ((pp[4] + pp[5]) + (pp[6] + pp[7]));
        out += simd_shuffle_xor(out, 1);
        out += simd_shuffle_xor(out, 2);
        // the recurrence output is stored as T by the stock kernel
        out = float(static_cast<T>(out));

        // gated RMS norm over the head's Dv outputs (all simdgroups of the threadgroup)
        float sq = simd_sum(lane_in_row == 0 ? out * out : 0.0f);
        if (lane == 0) part[t][sgi] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int i = 0; i < NSGH; i++) tot += part[t][i];
        if (lane_in_row == 0) {{
            float rn = metal::precise::rsqrt(tot / float(Dv) + EPS);
            float zv = float(z[(t * Hv + hv_idx) * Dv + dv_idx]);
            u[(t * Hv + hv_idx) * Dv + dv_idx] = static_cast<T>(out * rn * nwv * {gate});
        }}

        q_ += Hk * Dk;
        k_ += Hk * Dk;
        v_ += Hv * Dv;
    }}
    for (int i = 0; i < values_per_lane; ++i) o_state[i] = state[i];
"""


def gdn_rec(q, k, v, g, beta, state, z, nw, *, eps: float = 1e-6, act: str = "sigmoid", replay=None):
    """Gated-delta recurrence + ``RMSNormGated``: returns ``u`` [1, T, Hv * Dv]
    (the input of ``out_proj``) and the new state. ``state`` [1, Hv, Dv, Dk] f32.

    ``replay = (pk, pv, pg, pbeta, nk)``: ``state`` is the state in front of the
    previous pass; its first ``nk`` tokens are replayed first, and the state
    after them is returned as a third output.
    """
    _, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    assert Dk == 128 and Dv % 8 == 0 and g.dtype == mx.float32 and state.dtype == mx.float32
    ins = [q, k, v, g, beta, state, z, nw]
    names = ["q", "k", "v", "g", "beta", "state_in", "z", "nw"]
    outs, shapes, dtypes = ["u", "state_out"], [(1, T, Hv * Dv), state.shape], [q.dtype, mx.float32]
    tmpl = [("T", q.dtype), ("NT", T), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)]
    if replay is not None:
        ins += list(replay)
        names += ["pk", "pv", "pg", "pbeta", "nk"]
        outs.append("state_mid")
        shapes.append(state.shape)
        dtypes.append(mx.float32)
    return _kernel("gdn_rec" + ("_r" if replay is not None else ""), names, outs,
                   _gdn_rec_source(eps, act, replay is not None))(
        inputs=ins, template=tmpl, grid=(32, (Dv // 8) * Hv, 1), threadgroup=(32, Dv // 8, 1),
        output_shapes=shapes, output_dtypes=dtypes)


_GDN_OUT = _IDS + """
    constexpr int V = 8;
    constexpr int BLOCK = 32 * V;
    constexpr int R = 4;
    const int n0 = sg * R;
    if (n0 >= D) return;
    float red[NT][R];
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int r = 0; r < R; r++) red[t][r] = 0.0f;
    for (int blk = 0; blk < KU / BLOCK; blk++) {
        const int k = blk * BLOCK + int(lane) * V;
        const int g = k / 64;
        float xv[NT][V];
        float xs[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
            xs[t] = 0.0f;
#pragma unroll
            for (int i = 0; i < V; i++) {
                xv[t][i] = float(u[t * KU + k + i]);
                xs[t] += xv[t][i];
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            const device uint32_t* p = w + size_t(n0 + r) * (KU / 4) + k / 4;
            float sc = float(scales[(n0 + r) * (KU / 64) + g]);
            float bi = float(biases[(n0 + r) * (KU / 64) + g]);
""" + _Q8.replace("\n                ", "\n            ") + """
#pragma unroll
            for (int t = 0; t < NT; t++) {
                float d = 0.0f;
#pragma unroll
                for (int i = 0; i < V; i++) d = fma(xv[t][i], wq[i], d);
                red[t][r] += sc * d + bi * xs[t];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            float o = simd_sum(red[t][r]);
            if (lane == 0) {
                const int n = n0 + r;
#pragma unroll
                for (int s = 0; s < HC; s++)
                    hn[(t * HC + s) * D + n] = static_cast<T>(
                        fma(o, aux[t * AUXW + LR + s], float(h[(t * HC + s) * D + n])));
            }
        }
    }
"""


def gdn_out(u, out_w, h, aux, *, lowrank: int = 256, hc: int = 4):
    """``out_proj`` (8-bit group 64) and the residual inject: ``h + (W u) * inject``."""
    T, KU = u.shape[-2:]
    KD = h.shape[1]
    (hn,) = _kernel("gdn_out", ["u", "w", "scales", "biases", "h", "aux"], ["hn"], _GDN_OUT)(
        inputs=[u, *out_w, h, aux],
        template=[("T", h.dtype), ("NT", T), ("KU", KU), ("D", KD // hc), ("HC", hc), ("LR", lowrank),
                  ("AUXW", aux.shape[1]), ("NSG", 2)],
        output_shapes=[(T, KD)], output_dtypes=[h.dtype], **_grid(KD // hc // 4))
    return hn


# ------------------------------------------------- MoE with shared expert reads
# Consecutive tokens share experts (4 tokens route to ~21 distinct experts of
# 32 on real text), so the verify pass reads each distinct expert once and
# applies it to every token routed to it.
_MOE_ROUTE_U = """
    constexpr int R = E / 32;
    constexpr int NU = NT * K;            // most distinct experts
    const uint lane = thread_index_in_simdgroup;
    // umap[u, t] = slot of token t at distinct expert u, or -1
    for (int i = int(lane); i < NU * NT; i += 32) umap[i] = -1;
    for (int i = int(lane); i < NU; i += 32) ulist[i] = 0xffffffffu;
    uint ul[NU];
    int nu = 0;
#pragma unroll
    for (int t = 0; t < NT; t++) {
        float val[R];
#pragma unroll
        for (int i = 0; i < R; i++) val[i] = logits[t * E + lane + 32 * i];
        float sel[K];
        int win[K];
#pragma unroll
        for (int k = 0; k < K; k++) {
            float best = -INFINITY;
            int be = E;
#pragma unroll
            for (int i = 0; i < R; i++) {
                if (val[i] > best) {
                    best = val[i];
                    be = int(lane) + 32 * i;
                }
            }
            float top = simd_max(best);
            int winner = simd_min(best == top ? be : E);
#pragma unroll
            for (int i = 0; i < R; i++) {
                if (int(lane) + 32 * i == winner) val[i] = -INFINITY;
            }
            sel[k] = top;
            win[k] = winner;
        }
        if (lane == 0) {
            const float top0 = sel[0];
            float total = 0.0f;
#pragma unroll
            for (int k = 0; k < K; k++) {
                sel[k] = metal::precise::exp(sel[k] - top0);
                total += sel[k];
            }
            for (int k = 0; k < K; k++) {
                idx[t * K + k] = win[k];
                wts[t * K + k] = sel[k] / total;
                int pos = -1;
                for (int j = 0; j < nu; j++) {
                    if (ul[j] == uint(win[k])) pos = j;
                }
                if (pos < 0) {
                    pos = nu;
                    ul[nu] = win[k];
                    ulist[nu] = win[k];
                    nu++;
                }
                umap[pos * NT + t] = k;
            }
        }
    }
"""


def moe_route_u(logits, top_k: int = 8):
    """``moe_route`` plus the distinct experts: ``ulist`` [T * K] (0xffffffff past
    the last one) and ``umap`` [T * K, T], the slot of each token at each
    distinct expert (-1 when the token is not routed to it)."""
    T, E = logits.shape
    return _kernel("moe_route_u", ["logits"], ["idx", "wts", "ulist", "umap"], _MOE_ROUTE_U)(
        inputs=[logits], template=[("NT", T), ("E", E), ("K", top_k)],
        grid=(32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(T, top_k), (T, top_k), (T * top_k,), (T * top_k, T)],
        output_dtypes=[mx.uint32, mx.float32, mx.uint32, mx.int32])


_MOE_EXPERT_IN_U = _IDS + """
    constexpr int V = 16;
    constexpr int BLOCK = 32 * V;
    constexpr int NB = D / BLOCK;
    constexpr int PER = HID / 2;          // simdgroups per distinct expert: 2 hidden units each
    const int u = sg / PER;
    if (u >= NT * K) return;
    const uint exu = ulist[u];
    if (exu == 0xffffffffu) return;
    const size_t ex = exu;
    const int j0 = (sg % PER) * 2;
    int slot[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) slot[t] = umap[u * NT + t];
    float red[NT][4];
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int r = 0; r < 4; r++) red[t][r] = 0.0f;
    for (int blk = 0; blk < NB; blk++) {
        const int k = blk * BLOCK + int(lane) * V;
        const int g = k / 64;
        float wq[4][V];
        float sc[4];
        float bi[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const size_t row = ex * HID + j0 + (r & 1);
            const device uint32_t* p = (r < 2 ? gw : uw) + row * (D / 8) + k / 8;
            sc[r] = float((r < 2 ? gs : us)[row * (D / 64) + g]);
            bi[r] = float((r < 2 ? gb : ub)[row * (D / 64) + g]);
            uint32_t q0 = p[0];
            uint32_t q1 = p[1];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                wq[r][i] = float((q0 >> (4 * i)) & 0xfu);
                wq[r][8 + i] = float((q1 >> (4 * i)) & 0xfu);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (slot[t] >= 0) {
                float xv[V];
                float xs = 0.0f;
#pragma unroll
                for (int i = 0; i < V; i++) {
                    xv[i] = float(x[t * D + k + i]);
                    xs += xv[i];
                }
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < V; i++) d = fma(xv[i], wq[r][i], d);
                    red[t][r] += sc[r] * d + bi[r] * xs;
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (slot[t] >= 0) {
            float g0 = simd_sum(red[t][0]);
            float g1 = simd_sum(red[t][1]);
            float u0 = simd_sum(red[t][2]);
            float u1 = simd_sum(red[t][3]);
            if (lane == 0) {
                hid[(t * K + slot[t]) * HID + j0] = q4_silu(g0) * u0;
                hid[(t * K + slot[t]) * HID + j0 + 1] = q4_silu(g1) * u1;
            }
        }
    }
"""


def moe_expert_in_u(x, ulist, umap, ex_gate, ex_up, top_k: int = 8):
    """``moe_expert_in`` reading each distinct expert once: [T, K, HID] f32."""
    T, D = x.shape
    HID = ex_gate[0].shape[1]
    (hid,) = _kernel("moe_expert_in_u", ["x", "ulist", "umap", "gw", "gs", "gb", "uw", "us", "ub"], ["hid"],
                     _MOE_EXPERT_IN_U)(
        inputs=[x, ulist, umap, *ex_gate, *ex_up],
        template=[("NT", T), ("D", D), ("K", top_k), ("HID", HID), ("NSG", 2)],
        output_shapes=[(T, top_k, HID)], output_dtypes=[mx.float32], **_grid(T * top_k * HID // 2))
    return hid


_MOE_OUT_U = _IDS + """
    constexpr int R = 4;                  // output features per simdgroup
    constexpr int V = HID / 32;           // hidden values per lane (16)
    const int n0 = sg * R;
    if (n0 >= D) return;
    float acc[NT][R];
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int r = 0; r < R; r++) acc[t][r] = 0.0f;
    const int g = lane * V / 64;
    for (int u = 0; u < NT * K; u++) {
        const uint exu = ulist[u];
        if (exu == 0xffffffffu) break;
        const size_t ex = exu;
        float wq[R][V];
        float sc[R];
        float bi[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const size_t row = ex * D + n0 + r;
            const device uint32_t* p = dw + row * (HID / 8) + lane * 2;
            sc[r] = float(ds[row * (HID / 64) + g]);
            bi[r] = float(db[row * (HID / 64) + g]);
            uint32_t q0 = p[0];
            uint32_t q1 = p[1];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                wq[r][i] = float((q0 >> (4 * i)) & 0xfu);
                wq[r][8 + i] = float((q1 >> (4 * i)) & 0xfu);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const int slot = umap[u * NT + t];
            if (slot >= 0) {
                const float wgt = wts[t * K + slot];
                float hv[V];
                float hs = 0.0f;
#pragma unroll
                for (int i = 0; i < V; i++) {
                    hv[i] = hid[(t * K + slot) * HID + lane * V + i];
                    hs += hv[i];
                }
#pragma unroll
                for (int r = 0; r < R; r++) {
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < V; i++) d = fma(hv[i], wq[r][i], d);
                    acc[t][r] += wgt * (sc[r] * d + bi[r] * hs);
                }
            }
        }
    }
    {
        // shared expert: 8-bit, V bytes per lane, read once for all tokens
        const int gsh = lane * V / GSS;
        float sq[R][V];
        float sc[R];
        float bi[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int row = n0 + r;
            const device uint32_t* p = sdw + row * (SH / 4) + lane * (V / 4);
            sc[r] = float(sds[row * (SH / GSS) + gsh]);
            bi[r] = float(sdb[row * (SH / GSS) + gsh]);
#pragma unroll
            for (int j = 0; j < V / 4; j++) {
                uint32_t qw = p[j];
#pragma unroll
                for (int i = 0; i < 4; i++) sq[r][4 * j + i] = float((qw >> (8 * i)) & 0xffu);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; t++) {
            float sv[V];
            float ssum = 0.0f;
#pragma unroll
            for (int i = 0; i < V; i++) {
                sv[i] = sh[t * SH + lane * V + i];
                ssum += sv[i];
            }
            const float sg_t = sgt[t];
#pragma unroll
            for (int r = 0; r < R; r++) {
                float d = 0.0f;
#pragma unroll
                for (int i = 0; i < V; i++) d = fma(sv[i], sq[r][i], d);
                acc[t][r] += sg_t * (sc[r] * d + bi[r] * ssum);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            float o = simd_sum(acc[t][r]);
            if (lane == 0) {
                const int n = n0 + r;
#pragma unroll
                for (int s = 0; s < HC; s++)
                    hn[(t * HC + s) * D + n] = static_cast<T>(
                        fma(o, aux[t * AUXW + LR + s], float(h[(t * HC + s) * D + n])));
            }
        }
    }
"""


def moe_out_u(hid, wts, ulist, umap, sh, sgt, ex_down, sh_down, h, aux, *, shared_group: int = 128,
              lowrank: int = 256, hc: int = 4):
    """``moe_out`` reading each distinct expert's down rows once."""
    T, K, HID = hid.shape
    KD = h.shape[1]
    D = KD // hc
    SH = sh.shape[1]
    assert HID == 512 and SH == 512
    (hn,) = _kernel("moe_out_u", ["hid", "wts", "ulist", "umap", "sh", "sgt", "dw", "ds", "db", "sdw", "sds", "sdb",
                                  "h", "aux"], ["hn"], _MOE_OUT_U)(
        inputs=[hid, wts, ulist, umap, sh, sgt, *ex_down, *sh_down, h, aux],
        template=[("T", h.dtype), ("NT", T), ("D", D), ("K", K), ("HID", HID), ("SH", SH),
                  ("GSS", shared_group), ("HC", hc), ("LR", lowrank), ("AUXW", aux.shape[1]), ("NSG", 2)],
        output_shapes=[(T, KD)], output_dtypes=[h.dtype], **_grid(D // 4))
    return hn
