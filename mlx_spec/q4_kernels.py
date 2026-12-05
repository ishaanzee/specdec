"""Hand-written Metal kernels for Qwen4-35B-A3B decode / verify passes (T <= 6 rows).

The stock graph runs ~60 small ops per layer around its weight reads (norms,
activations, slices, gathers, 32-row matvecs, a float32 router matmul at 15
GB/s). Each one is its own GPU dispatch, and a dispatch that depends on the
previous one costs ~3-6 us of latency on top of its work, so a layer took
~700 us for ~540 us worth of memory reads. These kernels do a layer in 11
dependent stages (see ``q4_fast``), compute in fp32 and round only values that
are stored as bf16:

* ``hc_mix`` (``hc_down`` + ``hc_up``): one ``GatedResidual`` (hyper-connection
  mixer), the per-stream RMS norm folded into the down matvec. ``hc_inject`` is
  the residual add ``h + o * inject`` after an attention sublayer.
* ``moe_in``: router logits (bf16 matvec), the shared expert's hidden
  activation and its gate. ``moe_route``: top-8 + softmax. ``moe_expert_in``:
  ``silu(gate x) * (up x)`` of the routed experts (``moe_route_u`` /
  ``moe_expert_in_u`` read each distinct expert once when several rows share
  it). ``moe_out``: expert and shared down projections, mixed and injected.
* ``gdn_in``: qkv projection + conv over time + silu + q/k L2 norm, and g / beta
  from the a / b projections. ``gdn_rec``: the gated-delta recurrence (the state
  arithmetic of mlx-lm's packed kernel, bit for bit) + the gated RMS norm.
  ``gdn_out``: out projection + residual inject. The ``replay`` variants redo
  the kept tokens of a partly rejected previous pass instead of a separate
  rollback pass over every layer's state.

Design numbers measured on the M3 Pro (18 GPU cores): raw reads reach ~130
GB/s; a kernel stays memory-bound up to roughly 5-8 lane-operations per weight
byte; a matrix with few rows needs its K range split over several simdgroups
(``hc_down``) or it leaves most of the GPU idle. Every kernel takes T as a
template constant and reads each weight once for all T rows; the per-row
expert reads are the only cost that grows with T.

Tests: ``tests/test_q4_kernels.py`` (random weights, fp32 references).
"""

from __future__ import annotations

import hashlib
from typing import Dict, NamedTuple, Tuple

import mlx.core as mx

_HEADER = """
#include <metal_simdgroup>
inline float q4_sigmoid(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
inline float q4_silu(float x) { return x * q4_sigmoid(x); }
// The 8 consecutive BITS-bit values from value index k (a multiple of 8) of an
// affine-quantized row stored as uint32 words (MLX's little-endian bit stream).
template <int BITS>
inline void q4_unpack8(const device uint32_t* row, int k, thread float* dst) {
    const int byte = k * BITS / 8;
    const device uint32_t* p = row + byte / 4;
    if (BITS == 8) {
        uint32_t a = p[0];
        uint32_t b = p[1];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            dst[i] = float((a >> (8 * i)) & 0xffu);
            dst[4 + i] = float((b >> (8 * i)) & 0xffu);
        }
    } else if (BITS == 4) {
        uint32_t a = p[0];
#pragma unroll
        for (int i = 0; i < 8; i++) dst[i] = float((a >> (4 * i)) & 0xfu);
    } else {
        // 5 or 6 bits: 40 / 48 bits that start at a byte offset inside two words.
        // lo = the first 32 of them, hi = the rest (32-bit operations only).
        const uint sh = uint(byte % 4) * 8u;
        const uint32_t a = p[0];
        const uint32_t b = p[1];
        const uint32_t lo = sh == 0u ? a : (a >> sh) | (b << (32u - sh));
        const uint32_t hi = b >> sh;
        constexpr uint M = (1u << BITS) - 1u;
        constexpr int NLO = 32 / BITS;        // values that lie entirely in lo
#pragma unroll
        for (int i = 0; i < NLO; i++) dst[i] = float((lo >> (BITS * i)) & M);
        // the value that straddles lo / hi, then the ones in hi
        constexpr int REM = 32 - NLO * BITS;  // its bits in lo
        dst[NLO] = float(((lo >> (NLO * BITS)) | (hi << REM)) & M);
#pragma unroll
        for (int i = NLO + 1; i < 8; i++) dst[i] = float((hi >> (BITS * i - 32)) & M);
    }
}
"""


class QW(NamedTuple):
    """An affine-quantized weight: packed words, scales, biases, bits, group size."""

    w: mx.array
    s: mx.array
    b: mx.array
    bits: int = 8
    group: int = 64


def _qw(x, bits: int = 8, group: int = 64) -> QW:
    return x if isinstance(x, QW) else QW(x[0], x[1], x[2], bits, group)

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
    return f"""
    constexpr float EPS = {eps!r}f;
    constexpr int V = 8;
    constexpr int BLOCK = 32 * V;
    constexpr int R = 4;                  // weight rows per row group
    constexpr int KD = HC * D;
    constexpr int KG = KD / GD;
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
        const int g = k / GD;
        float wq[R][V];
        float sc[R];
        float bi[R];
#pragma unroll
        for (int r = 0; r < R; r++) {{
            const int row = min(row0 + r, N - 1);
            q4_unpack8<BD>(w + size_t(row) * (KD * BD / 32), k, wq[r]);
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


_HC_UP = """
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
    const device uint32_t* rowp = w + size_t(row) * (LR * BU / 32);
    const float sc = float(scales[row * (LR / GU) + kl * VL / GU]);
    const float bi = float(biases[row * (LR / GU) + kl * VL / GU]);
    float d[NT];
    float xs[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
        d[t] = 0.0f;
        xs[t] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < VL / 8; j++) {
        float wq[8];
        q4_unpack8<BU>(rowp, kl * VL + j * 8, wq);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float wv = wq[i];
#pragma unroll
            for (int t = 0; t < NT; t++) {
                float lv = aux[t * AUXW + kl * VL + j * 8 + i];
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


def hc_mix(h: mx.array, wt: mx.array, down, up, *, n_rows: int, lowrank: int = 256, hc: int = 4,
            eps: float = 1e-6, kp: int = 8):
    """One ``GatedResidual`` for ``h`` [T, hc*d] (bf16).

    ``down`` / ``up`` are the two quantized linears (``QW``, or (weight, scales,
    biases) for 8-bit group 64); ``n_rows`` is the down matrix's row count (lowrank, plus
    hc inject rows when the mixer combines). The down matvec is split over
    ``kp`` simdgroups per group of 4 rows (it has only 260 rows: one simdgroup
    per row group leaves the GPU mostly idle); the up matvec uses one simdgroup
    per output feature, 8 lanes per stream.

    Returns ``(mixed [T, d] bf16, aux [T, n_pad + hc] f32)``:
    ``aux[:, :lowrank]`` is silu(down / hc), ``aux[:, lowrank:lowrank + hc]`` the
    inject (``2 * sigmoid``) when the mixer combines, the last hc columns the
    per-stream 1 / rms.
    """
    T, KD = h.shape
    d = KD // hc
    assert hc == 4 and lowrank == 256 and kp % hc == 0
    n_pad = (n_rows + 3) // 4 * 4
    down, up = _qw(down), _qw(up)
    assert up.group >= 32
    tmpl = [("T", h.dtype), ("NT", T), ("N", n_rows), ("LR", lowrank), ("HC", hc), ("D", d)]
    (aux,) = _kernel("hc_down", ["h", "wt", "w", "scales", "biases"], ["aux"], _hc_down_source(eps))(
        inputs=[h, wt, *down[:3]], template=tmpl + [("KP", kp), ("BD", down.bits), ("GD", down.group)],
        output_shapes=[(T, n_pad + hc)],
        output_dtypes=[mx.float32], grid=(32, kp * (n_pad // 4), 1), threadgroup=(32, kp, 1))
    (mixed,) = _kernel("hc_up", ["h", "wt", "aux", "w", "scales", "biases"], ["mixed"], _HC_UP)(
        inputs=[h, wt, aux, *up[:3]], template=tmpl + [("NSG", 2), ("BU", up.bits), ("GU", up.group)],
        output_shapes=[(T, d)],
        output_dtypes=[h.dtype], **_grid(d))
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


# ------------------------------------------------------------------------- MoE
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
                float sc = float((r < 2 ? gs : us)[row * (D / GSS) + g]);
                float bi = float((r < 2 ? gb : ub)[row * (D / GSS) + g]);
                float wq[8];
                q4_unpack8<BS>((r < 2 ? gw : uw) + size_t(row) * (D * BS / 32), k, wq);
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
            float sc = float(ss[k / 64]);
            float bi = float(sb[k / 64]);
            float wq[8];
            q4_unpack8<8>(sw, k, wq);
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

    ``x`` [T, d] bf16; ``router_w`` [E, d] bf16; ``sh_gate`` / ``sh_up`` [SH, d]
    (``QW`` of one format, or 8-bit tuples with ``shared_group``); ``sh_sgate``
    8-bit group 64 [1, d].
    Returns ``logits`` [T, E], ``sh`` [T, SH] = silu(gate x) * (up x), ``sgt`` [T]
    = sigmoid(shared_expert_gate x), all f32.
    """
    T, D = x.shape
    E = router_w.shape[0]
    SH = sh_gate[0].shape[0]
    sh_gate, sh_up = _qw(sh_gate, 8, shared_group), _qw(sh_up, 8, shared_group)
    assert (sh_gate.bits, sh_gate.group) == (sh_up.bits, sh_up.group)
    return _kernel("moe_in", ["x", "rw", "gw", "gs", "gb", "uw", "us", "ub", "sw", "ss", "sb"],
                   ["logits", "sh", "sgt"], _MOE_IN)(
        inputs=[x, router_w, *sh_gate[:3], *sh_up[:3], *sh_sgate[:3]],
        template=[("NT", T), ("D", D), ("E", E), ("SH", SH), ("BS", sh_gate.bits), ("GSS", sh_gate.group),
                  ("NSG", 2)],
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
        inputs=[x, idx, *ex_gate[:3], *ex_up[:3]],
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
            const device uint32_t* rowp = sdw + size_t(row) * (SH * BS / 32);
            float sc = float(sds[row * (SH / GSS) + g]);
            float bi = float(sdb[row * (SH / GSS) + g]);
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < V / 8; j++) {
                float wq[8];
                q4_unpack8<BS>(rowp, lane * V + j * 8, wq);
#pragma unroll
                for (int i = 0; i < 8; i++) d = fma(sv[8 * j + i], wq[i], d);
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
    sh_down = _qw(sh_down, 8, shared_group)
    (hn,) = _kernel("moe_out", ["hid", "wts", "idx", "sh", "sgt", "dw", "ds", "db", "sdw", "sds", "sdb", "h", "aux"],
                    ["hn"], _MOE_OUT)(
        inputs=[hid, wts, idx, sh, sgt, *ex_down[:3], *sh_down[:3], h, aux],
        template=[("T", h.dtype), ("NT", T), ("D", D), ("K", K), ("HID", HID), ("SH", SH),
                  ("BS", sh_down.bits), ("GSS", sh_down.group), ("HC", hc), ("LR", lowrank), ("AUXW", aux.shape[1]), ("NSG", 2)],
        output_shapes=[(T, KD)], output_dtypes=[h.dtype], **_grid(D // 4))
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
        inputs=[x, ulist, umap, *ex_gate[:3], *ex_up[:3]],
        template=[("NT", T), ("D", D), ("K", top_k), ("HID", HID), ("NSG", 2)],
        output_shapes=[(T, top_k, HID)], output_dtypes=[mx.float32], **_grid(T * top_k * HID // 2))
    return hid



# ------------------------------------------------------------------ gated delta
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
            const int grp = ab ? kk / 64 : kk / GQ;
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
                float wq[V];
                if (ab) q4_unpack8<8>(wp + size_t(row0 + r) * (D / 4), kk, wq);     // a / b stay 8-bit group 64
                else q4_unpack8<BQ>(wp + size_t(row0 + r) * (D * BQ / 32), kk, wq);
                const int ng = ab ? D / 64 : D / GQ;
                float sc = float(sp[(row0 + r) * ng + grp]);
                float bi = float(bp[(row0 + r) * ng + grp]);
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

    One pass computes the qkv projection (``QW``; a / b are 8-bit group 64), the conv over time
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
    qkv_w = _qw(qkv_w)
    ins = [x, *qkv_w[:3], *a_w[:3], *b_w[:3], conv_state, convw, A_log, dt_bias]
    names = ["x", "w", "scales", "biases", "aw", "as_", "ab_", "bw", "bs", "bb", "conv_state", "convw", "A_log", "dt_bias"]
    outs = ["q", "k", "v", "g", "beta", "conv_new", "qkv"]
    shapes = [(1, T, n_k, dk), (1, T, n_k, dk), (1, T, n_v, dk), (1, T, n_v), (1, T, n_v), (1, ks - 1, CD), (T, CD)]
    dtypes = [dt, dt, dt, mx.float32, dt, dt, dt]
    tmpl = [("T", dt), ("NT", T), ("D", D), ("CD", CD), ("KS", ks), ("HK", n_k), ("HV", n_v),
            ("BQ", qkv_w.bits), ("GQ", qkv_w.group)]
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
        const int g = k / GO;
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
            float sc = float(scales[(n0 + r) * (KU / GO) + g]);
            float bi = float(biases[(n0 + r) * (KU / GO) + g]);
            float wq[8];
            q4_unpack8<BO>(w + size_t(n0 + r) * (KU * BO / 32), k, wq);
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
    """``out_proj`` and the residual inject: ``h + (W u) * inject``."""
    T, KU = u.shape[-2:]
    KD = h.shape[1]
    out_w = _qw(out_w)
    (hn,) = _kernel("gdn_out", ["u", "w", "scales", "biases", "h", "aux"], ["hn"], _GDN_OUT)(
        inputs=[u, *out_w[:3], h, aux],
        template=[("T", h.dtype), ("NT", T), ("KU", KU), ("D", KD // hc), ("HC", hc), ("LR", lowrank),
                  ("AUXW", aux.shape[1]), ("NSG", 2), ("BO", out_w.bits), ("GO", out_w.group)],
        output_shapes=[(T, KD)], output_dtypes=[h.dtype], **_grid(KD // hc // 4))
    return hn


# -------------------------------------------------------------------- attention
def _att_in_source(eps: float, log_base: float) -> str:
    return f"""
    constexpr float EPS = {eps!r}f;
    constexpr float LOGB = {log_base!r}f;       // log(rope base)
    constexpr int V = 8;
    constexpr int BLOCK = 32 * V;
    constexpr int R = 8;                  // weight rows per simdgroup
    constexpr int HD = 256;               // head dim = rows per threadgroup (32 simdgroups)
    constexpr int NQ = 2 * NH;            // q_proj threadgroups: q and gate of each head
    constexpr int ROT = RD / 2;           // rope rotates (e, e + ROT) for e < ROT
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const int tg = threadgroup_position_in_grid.y;
    // kind: 0 q, 1 output gate, 2 k, 3 v, 4 indexer key
    const int kind = tg < NQ ? (tg & 1) : tg < NQ + NKV ? 2 : tg < NQ + 2 * NKV ? 3 : 4;
    const int hd = kind < 2 ? tg / 2 : kind == 2 ? tg - NQ : kind == 3 ? tg - NQ - NKV : 0;
    const int e0 = int(sgi) * R;          // position inside the head / group of rows
    // row of the matrix: q_proj holds [q (HD), gate (HD)] per head; the indexer key is the last IK rows
    const int row0 = kind < 2 ? tg * HD + e0 : kind == 4 ? IQ + e0 : hd * HD + e0;
    const bool idle = kind == 4 && e0 >= IK;
    const device uint32_t* wp = kind < 2 ? qw : kind == 2 ? kw : kind == 3 ? vw : iw;
    const device T* sp = kind < 2 ? qs : kind == 2 ? ks : kind == 3 ? vs : is_;
    const device T* bp = kind < 2 ? qb : kind == 2 ? kb : kind == 3 ? vb : ib;

    // The 8 rows in two passes of 4: 8 rows' accumulators for every token at
    // once made the kernel ~25% slower per byte than the 4-row kernels.
    constexpr int RP = 4;
    float pv[NT][R];
    for (int pass = 0; pass < R / RP; pass++) {{
        float red[NT][RP];
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int r = 0; r < RP; r++) red[t][r] = 0.0f;
        if (!idle) {{
            const int rbase = row0 + pass * RP;
            for (int blk = 0; blk < D / BLOCK; blk++) {{
                const int kk = blk * BLOCK + int(lane) * V;
                const int grp = kk / GA;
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
                for (int r = 0; r < RP; r++) {{
                    float wq[V];
                    q4_unpack8<BA>(wp + size_t(rbase + r) * (D * BA / 32), kk, wq);
                    float sc = float(sp[(rbase + r) * (D / GA) + grp]);
                    float bi = float(bp[(rbase + r) * (D / GA) + grp]);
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
        // the projections as a separate matvec would store them
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int r = 0; r < RP; r++) pv[t][pass * RP + r] = float(static_cast<T>(simd_sum(red[t][r])));
    }}

    if (kind == 1 || kind >= 3) {{
        if (lane == 0 && !idle) {{
#pragma unroll
            for (int t = 0; t < NT; t++) {{
#pragma unroll
                for (int r = 0; r < R; r++) {{
                    const int e = e0 + r;
                    if (kind == 1) sg[t * NH * HD + hd * HD + e] = q4_sigmoid(pv[t][r]);
                    else if (kind == 3) v[(hd * NT + t) * HD + e] = static_cast<T>(pv[t][r]);
                    else ik[t * IK + e] = static_cast<T>(pv[t][r]);
                }}
            }}
        }}
        return;
    }}

    // q / k: RMS norm over the head, then RoPE on the first RD features
    threadgroup float vals[NT][HD];
    threadgroup float ssq[NT][HD / R];
    if (lane == 0) {{
#pragma unroll
        for (int t = 0; t < NT; t++) {{
            float sq = 0.0f;
#pragma unroll
            for (int r = 0; r < R; r++) {{
                vals[t][e0 + r] = pv[t][r];
                sq = fma(pv[t][r], pv[t][r], sq);
            }}
            ssq[t][sgi] = sq;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0) return;
    const float pos0 = float(off[0]);
#pragma unroll
    for (int t = 0; t < NT; t++) {{
        float tot = 0.0f;
        for (int i = 0; i < HD / R; i++) tot += ssq[t][i];
        const float rn = metal::precise::rsqrt(tot / float(HD) + EPS);
#pragma unroll
        for (int r = 0; r < R; r++) {{
            const int e = e0 + r;
            float y = vals[t][e] * rn * float(kind == 0 ? qn[e] : kn[e]);
            if (e < RD) {{
                const int pe = e < ROT ? e + ROT : e - ROT;
                const float yp = vals[t][pe] * rn * float(kind == 0 ? qn[pe] : kn[pe]);
                const float theta = (pos0 + float(t)) * metal::precise::exp(-float(e % ROT) * (LOGB / float(ROT)));
                const float c = metal::precise::cos(theta);
                const float s = metal::precise::sin(theta);
                y = e < ROT ? y * c - yp * s : yp * s + y * c;
            }}
            if (kind == 0) q[(hd * NT + t) * HD + e] = static_cast<T>(y);
            else k[(hd * NT + t) * HD + e] = static_cast<T>(y);
        }}
    }}
"""


def att_in(x, q_w, k_w, v_w, i_w, q_norm, k_norm, offset, *, n_heads: int = 16, n_kv: int = 2,
           head_dim: int = 256, rope_dims: int = 64, rope_base: float = 10000.0, eps: float = 1e-6,
           index_key_dim: int = 128):
    """The projections of a ``qwen4_exp`` attention layer for ``x`` [T, d].

    q_proj ([q, output gate] per head), k_proj, v_proj and the key rows of the
    indexer projection in one pass, with the q / k RMS norms and RoPE at
    positions ``offset + t`` (``offset``: uint32 [1]). All four matrices share
    one format. Returns ``q`` [1, n_heads, T, head_dim], ``sg`` = sigmoid(gate)
    [T, n_heads * head_dim] f32, ``k``, ``v`` [1, n_kv, T, head_dim] and the raw
    indexer key ``ik`` [1, T, index_key_dim].
    """
    import math

    T, D = x.shape
    q_w, k_w, v_w, i_w = _qw(q_w), _qw(k_w), _qw(v_w), _qw(i_w)
    fmt = (q_w.bits, q_w.group)
    assert all((m.bits, m.group) == fmt for m in (k_w, v_w, i_w)) and head_dim == 256
    assert q_w.w.shape[0] == 2 * n_heads * head_dim and k_w.w.shape[0] == n_kv * head_dim
    iq = i_w.w.shape[0] - index_key_dim
    n_tg = 2 * n_heads + 2 * n_kv + (index_key_dim + 255) // 256
    dt = x.dtype
    return _kernel("att_in", ["x", "qw", "qs", "qb", "kw", "ks", "kb", "vw", "vs", "vb", "iw", "is_", "ib",
                              "qn", "kn", "off"], ["q", "sg", "k", "v", "ik"],
                   _att_in_source(eps, math.log(rope_base)))(
        inputs=[x, *q_w[:3], *k_w[:3], *v_w[:3], *i_w[:3], q_norm, k_norm, offset],
        template=[("T", dt), ("NT", T), ("D", D), ("NH", n_heads), ("NKV", n_kv), ("RD", rope_dims),
                  ("IQ", iq), ("IK", index_key_dim), ("BA", fmt[0]), ("GA", fmt[1])],
        grid=(32, 32 * n_tg, 1), threadgroup=(32, 32, 1),
        output_shapes=[(1, n_heads, T, head_dim), (T, n_heads * head_dim), (1, n_kv, T, head_dim),
                       (1, n_kv, T, head_dim), (1, T, index_key_dim)],
        output_dtypes=[dt, mx.float32, dt, dt, dt])


_ATT_OUT = _IDS + """
    constexpr int V = 8;
    constexpr int BLOCK = 32 * V;         // = head dim: block b is head b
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
        const int g = k / GO;
        float xv[NT][V];
        float xs[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
            xs[t] = 0.0f;
#pragma unroll
            for (int i = 0; i < V; i++) {
                // attention output [heads, T, head_dim] times sigmoid(gate) [T, heads * head_dim]
                xv[t][i] = float(a[(blk * NT + t) * BLOCK + lane * V + i]) * gate[t * KU + k + i];
                xs[t] += xv[t][i];
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            float sc = float(scales[(n0 + r) * (KU / GO) + g]);
            float bi = float(biases[(n0 + r) * (KU / GO) + g]);
            float wq[8];
            q4_unpack8<BO>(w + size_t(n0 + r) * (KU * BO / 32), k, wq);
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


def att_out(a, gate, o_w, h, aux, *, lowrank: int = 256, hc: int = 4):
    """``o_proj(a * sigmoid(gate))`` and the residual inject. ``a``: the attention
    output [1, heads, T, 256] as SDPA returns it; ``gate``: ``att_in``'s ``sg``."""
    _, H, T, HD = a.shape
    assert HD == 256
    KD = h.shape[1]
    o_w = _qw(o_w)
    (hn,) = _kernel("att_out", ["a", "gate", "w", "scales", "biases", "h", "aux"], ["hn"], _ATT_OUT)(
        inputs=[a, gate, *o_w[:3], h, aux],
        template=[("T", h.dtype), ("NT", T), ("KU", H * HD), ("D", KD // hc), ("HC", hc), ("LR", lowrank),
                  ("AUXW", aux.shape[1]), ("NSG", 2), ("BO", o_w.bits), ("GO", o_w.group)],
        output_shapes=[(T, KD)], output_dtypes=[h.dtype], **_grid(KD // hc // 4))
    return hn
