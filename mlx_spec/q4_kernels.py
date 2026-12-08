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
* ``att_in``: the q / k / v / indexer projections of an attention layer with
  their norms and RoPE; ``att_out``: gate, out projection, residual inject.
  Past the indexer's token budget (2048): ``idx_score`` (scores of all key
  blocks), ``idx_select`` (each query's top 512 blocks, a radix select) and
  ``att_sparse`` (attention over the picked rows, split over the GPU).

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


def TOKEN_CHUNK(T: int) -> int:
    """Tokens a matvec kernel takes through its inner loop at once. With the inputs
    and accumulators of 6 tokens live the kernels ran out of registers (gdn_in: 378
    -> 751 us from 5 to 6 rows); from 6 on they take the tokens in groups and unpack
    each weight once per group (6 rows: 437 us). At 5 rows one group is still the
    faster way (378 against 493 us for 3 + 2)."""
    return T if T <= 5 else 3 if T == 6 else 4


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
            // TC tokens at a time (see TOKEN_CHUNK): the inputs of all NT do not fit in registers past 4
#pragma unroll
            for (int t0 = 0; t0 < NT; t0 += TC) {{
                float xv[TC][V];
                float xs[TC];
#pragma unroll
                for (int tt = 0; tt < TC; tt++) {{
                    xs[tt] = 0.0f;
                    if (t0 + tt < NT) {{
#pragma unroll
                        for (int i = 0; i < V; i++) {{
                            xv[tt][i] = float(x[(t0 + tt) * D + kk + i]);
                            xs[tt] += xv[tt][i];
                        }}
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
                    for (int tt = 0; tt < TC; tt++) {{
                        if (t0 + tt < NT) {{
                            float d = 0.0f;
#pragma unroll
                            for (int i = 0; i < V; i++) d = fma(xv[tt][i], wq[i], d);
                            red[t0 + tt][r] += sc * d + bi * xs[tt];
                        }}
                    }}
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
    tmpl = [("T", dt), ("NT", T), ("TC", TOKEN_CHUNK(T)), ("D", D), ("CD", CD), ("KS", ks), ("HK", n_k), ("HV", n_v),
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
#pragma unroll
        for (int t0 = 0; t0 < NT; t0 += TC) {      // TC tokens at a time (see TOKEN_CHUNK)
            float xv[TC][V];
            float xs[TC];
#pragma unroll
            for (int tt = 0; tt < TC; tt++) {
                xs[tt] = 0.0f;
                if (t0 + tt < NT) {
#pragma unroll
                    for (int i = 0; i < V; i++) {
                        xv[tt][i] = float(u[(t0 + tt) * KU + k + i]);
                        xs[tt] += xv[tt][i];
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; r++) {
                float sc = float(scales[(n0 + r) * (KU / GO) + g]);
                float bi = float(biases[(n0 + r) * (KU / GO) + g]);
                float wq[8];
                q4_unpack8<BO>(w + size_t(n0 + r) * (KU * BO / 32), k, wq);
#pragma unroll
                for (int tt = 0; tt < TC; tt++) {
                    if (t0 + tt < NT) {
                        float d = 0.0f;
#pragma unroll
                        for (int i = 0; i < V; i++) d = fma(xv[tt][i], wq[i], d);
                        red[t0 + tt][r] += sc * d + bi * xs[tt];
                    }
                }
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
        template=[("T", h.dtype), ("NT", T), ("TC", TOKEN_CHUNK(T)), ("KU", KU), ("D", KD // hc), ("HC", hc),
                  ("LR", lowrank), ("AUXW", aux.shape[1]), ("NSG", 2), ("BO", out_w.bits), ("GO", out_w.group)],
        output_shapes=[(T, KD)], output_dtypes=[h.dtype], **_grid(KD // hc // 4))
    return hn


# -------------------------------------------------------------------- attention
def _att_in_source(eps: float, log_base: float, iq: bool = False) -> str:
    """``iq``: also the indexer queries (kind 5), for contexts past the indexer budget."""
    # text that only the kernel with indexer queries has
    Q = (lambda yes, no="": yes) if iq else (lambda yes, no="": no)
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
    // kind: 0 q, 1 output gate, 2 k, 3 v, 4 indexer key{Q(", 5 indexer queries (HD / IK heads per threadgroup)")}
    constexpr int NIK = (IK + HD - 1) / HD;   // threadgroups of the indexer key
    const int kind = tg < NQ ? (tg & 1) : tg < NQ + NKV ? 2 : tg < NQ + 2 * NKV ? 3{Q(" : tg < NQ + 2 * NKV + NIK ? 4 : 5", " : 4")};
    const int hd = kind < 2 ? tg / 2 : kind == 2 ? tg - NQ : kind == 3 ? tg - NQ - NKV{Q(" : kind == 5 ? tg - NQ - 2 * NKV - NIK", "")} : 0;
    const int e0 = int(sgi) * R;          // position inside the head / group of rows
    // row of the matrix: q_proj holds [q (HD), gate (HD)] per head; the indexer key is the last IK rows{Q(", its queries the first IQ")}
    const int row0 = kind < 2 ? tg * HD + e0 : kind == 4 ? IQ + e0 : hd * HD + e0;
    const bool idle = {Q("kind == 5 ? row0 >= IQ : ", "")}kind == 4 && e0 >= IK;
    const device uint32_t* wp = kind < 2 ? qw : kind == 2 ? kw : kind == 3 ? vw : iw;
    const device T* sp = kind < 2 ? qs : kind == 2 ? ks : kind == 3 ? vs : is_;
    const device T* bp = kind < 2 ? qb : kind == 2 ? kb : kind == 3 ? vb : ib;

    // The 8 rows in two passes of 4: 8 rows' accumulators for every token at
    // once made the kernel ~25% slower per byte than the 4-row kernels.
    constexpr int RP = 4;
    const bool plain = kind == 1 || kind == 3 || kind == 4;     // stored as projected; the others are normed
    threadgroup float vals[NT][HD];
    threadgroup float ssq[NT][HD / R];
    float sqa[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) sqa[t] = 0.0f;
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
#pragma unroll
                for (int t0 = 0; t0 < NT; t0 += TC) {{      // TC tokens at a time (see TOKEN_CHUNK)
                    float xv[TC][V];
                    float xs[TC];
#pragma unroll
                    for (int tt = 0; tt < TC; tt++) {{
                        xs[tt] = 0.0f;
                        if (t0 + tt < NT) {{
#pragma unroll
                            for (int i = 0; i < V; i++) {{
                                xv[tt][i] = float(x[(t0 + tt) * D + kk + i]);
                                xs[tt] += xv[tt][i];
                            }}
                        }}
                    }}
#pragma unroll
                    for (int r = 0; r < RP; r++) {{
                        float wq[V];
                        q4_unpack8<BA>(wp + size_t(rbase + r) * (D * BA / 32), kk, wq);
                        float sc = float(sp[(rbase + r) * (D / GA) + grp]);
                        float bi = float(bp[(rbase + r) * (D / GA) + grp]);
#pragma unroll
                        for (int tt = 0; tt < TC; tt++) {{
                            if (t0 + tt < NT) {{
                                float d = 0.0f;
#pragma unroll
                                for (int i = 0; i < V; i++) d = fma(xv[tt][i], wq[i], d);
                                red[t0 + tt][r] += sc * d + bi * xs[tt];
                            }}
                        }}
                    }}
                }}
            }}
        }}
        // the pass's 4 rows, as a separate matvec would store them; kept nowhere else (8 rows of
        // every token in registers is what made 6 tokens cost twice 5)
#pragma unroll
        for (int t = 0; t < NT; t++) {{
#pragma unroll
            for (int r = 0; r < RP; r++) {{
                const float o = float(static_cast<T>(simd_sum(red[t][r])));
                const int e = e0 + pass * RP + r;
                if (lane == 0 && !idle) {{
                    if (kind == 1) sg[t * NH * HD + hd * HD + e] = q4_sigmoid(o);
                    else if (kind == 3) v[(hd * NT + t) * HD + e] = static_cast<T>(o);
                    else if (kind == 4) ik[t * IK + e] = static_cast<T>(o);
                    else {{
                        vals[t][e] = o;
                        sqa[t] = fma(o, o, sqa[t]);
                    }}
                }}
            }}
        }}
    }}
    if (plain) return;

    // q / k{Q(" / indexer queries")}: RMS norm over the head, then RoPE on the first RD features
    // the head's features inside the threadgroup: [h0, h0 + NW)
    const int NW = {Q("kind == 5 ? IK : ", "")}HD;
    const int h0 = e0 / NW * NW;
    if (lane == 0) {{
#pragma unroll
        for (int t = 0; t < NT; t++) ssq[t][sgi] = sqa[t];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0) return;
    const float pos0 = float(off[0]);
#pragma unroll
    for (int t = 0; t < NT; t++) {{
        float tot = 0.0f;
        for (int i = h0 / R; i < (h0 + NW) / R; i++) tot += ssq[t][i];
        const float rn = metal::precise::rsqrt(tot / float(NW) + EPS);
#pragma unroll
        for (int r = 0; r < R; r++) {{
            const int e = e0 + r - h0;    // feature of the head
            float y = vals[t][h0 + e] * rn * float(kind == 0 ? qn[e] : {Q("kind == 5 ? in_[e] : ", "")}kn[e]);
{Q("            if (kind == 5) y = float(static_cast<T>(y));   // mlx-lm stores the norm, then RoPE, as T")}
            if (e < RD) {{
                const int pe = e < ROT ? e + ROT : e - ROT;
                float yp = vals[t][h0 + pe] * rn * float(kind == 0 ? qn[pe] : {Q("kind == 5 ? in_[pe] : ", "")}kn[pe]);
{Q("                if (kind == 5) yp = float(static_cast<T>(yp));")}
                const float theta = (pos0 + float(t)) * metal::precise::exp(-float(e % ROT) * (LOGB / float(ROT)));
                const float c = metal::precise::cos(theta);
                const float s = metal::precise::sin(theta);
                y = e < ROT ? y * c - yp * s : yp * s + y * c;
            }}
            if (kind == 0) q[(hd * NT + t) * HD + e] = static_cast<T>(y);
{Q("            else if (kind == 5) iq[((hd * (HD / IK) + h0 / IK) * NT + t) * IK + e] = float(static_cast<T>(y));")}
            else k[(hd * NT + t) * HD + e] = static_cast<T>(y);
        }}
    }}
"""


def att_in(x, q_w, k_w, v_w, i_w, q_norm, k_norm, offset, *, n_heads: int = 16, n_kv: int = 2,
           head_dim: int = 256, rope_dims: int = 64, rope_base: float = 10000.0, eps: float = 1e-6,
           index_key_dim: int = 128, iq_norm=None):
    """The projections of a ``qwen4_exp`` attention layer for ``x`` [T, d].

    q_proj ([q, output gate] per head), k_proj, v_proj and the key rows of the
    indexer projection in one pass, with the q / k RMS norms and RoPE at
    positions ``offset + t`` (``offset``: uint32 [1]). All four matrices share
    one format. Returns ``q`` [1, n_heads, T, head_dim], ``sg`` = sigmoid(gate)
    [T, n_heads * head_dim] f32, ``k``, ``v`` [1, n_kv, T, head_dim] and the raw
    indexer key ``ik`` [1, T, index_key_dim].

    With ``iq_norm`` (the weight of the indexer's query norm) also the indexer
    queries ``iq`` [indexer heads, T, index_key_dim] f32: the first rows of the
    indexer projection, normed and rotated like ``q`` (rounded to the input
    dtype where mlx-lm stores them, so the block scores match its own closely).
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
    names = ["x", "qw", "qs", "qb", "kw", "ks", "kb", "vw", "vs", "vb", "iw", "is_", "ib", "qn", "kn", "off"]
    inputs = [x, *q_w[:3], *k_w[:3], *v_w[:3], *i_w[:3], q_norm, k_norm, offset]
    outs = ["q", "sg", "k", "v", "ik"]
    shapes = [(1, n_heads, T, head_dim), (T, n_heads * head_dim), (1, n_kv, T, head_dim),
              (1, n_kv, T, head_dim), (1, T, index_key_dim)]
    dtypes = [dt, mx.float32, dt, dt, dt]
    if iq_norm is not None:
        assert head_dim % index_key_dim == 0 and iq % index_key_dim == 0
        n_tg += (iq + head_dim - 1) // head_dim
        names, inputs, outs = names + ["in_"], inputs + [iq_norm], outs + ["iq"]
        shapes, dtypes = shapes + [(iq // index_key_dim, T, index_key_dim)], dtypes + [mx.float32]
    return _kernel("att_in_iq" if iq_norm is not None else "att_in", names, outs,
                   _att_in_source(eps, math.log(rope_base), iq_norm is not None))(
        inputs=inputs,
        template=[("T", dt), ("NT", T), ("TC", TOKEN_CHUNK(T)), ("D", D), ("NH", n_heads), ("NKV", n_kv),
                  ("RD", rope_dims), ("IQ", iq), ("IK", index_key_dim), ("BA", fmt[0]), ("GA", fmt[1])],
        grid=(32, 32 * n_tg, 1), threadgroup=(32, 32, 1), output_shapes=shapes, output_dtypes=dtypes)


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
#pragma unroll
        for (int t0 = 0; t0 < NT; t0 += TC) {      // TC tokens at a time (see TOKEN_CHUNK)
            float xv[TC][V];
            float xs[TC];
#pragma unroll
            for (int tt = 0; tt < TC; tt++) {
                xs[tt] = 0.0f;
                if (t0 + tt < NT) {
#pragma unroll
                    for (int i = 0; i < V; i++) {
                        // attention output [heads, T, head_dim] times sigmoid(gate) [T, heads * head_dim]
                        xv[tt][i] = float(a[(blk * NT + t0 + tt) * BLOCK + lane * V + i]) * gate[(t0 + tt) * KU + k + i];
                        xs[tt] += xv[tt][i];
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; r++) {
                float sc = float(scales[(n0 + r) * (KU / GO) + g]);
                float bi = float(biases[(n0 + r) * (KU / GO) + g]);
                float wq[8];
                q4_unpack8<BO>(w + size_t(n0 + r) * (KU * BO / 32), k, wq);
#pragma unroll
                for (int tt = 0; tt < TC; tt++) {
                    if (t0 + tt < NT) {
                        float d = 0.0f;
#pragma unroll
                        for (int i = 0; i < V; i++) d = fma(xv[tt][i], wq[i], d);
                        red[t0 + tt][r] += sc * d + bi * xs[tt];
                    }
                }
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
        template=[("T", h.dtype), ("NT", T), ("TC", TOKEN_CHUNK(T)), ("KU", H * HD), ("D", KD // hc), ("HC", hc),
                  ("LR", lowrank), ("AUXW", aux.shape[1]), ("NSG", 2), ("BO", o_w.bits), ("GO", o_w.group)],
        output_shapes=[(T, KD)], output_dtypes=[h.dtype], **_grid(KD // hc // 4))
    return hn


# ------------------------------------------------- sparse attention's indexer
# Past the indexer's token budget every query attends to its TOPK best-scoring
# blocks of RATIO keys and to its own, incomplete block (mlx-lm ``QSAIndexer``).

_IDX_SCORE = """
    const uint b = thread_position_in_grid.x;
    const uint nb = (meta[0] + NT) / RATIO;       // complete blocks in the cache, this pass's rows included
    if (b >= nb) return;
    // the block's key sits in the row of its last token
    const device T* kp = bk + (size_t(b) * RATIO + (RATIO - 1)) * IK;
    float d[NT][NIQ];
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
        for (int h = 0; h < NIQ; h++) d[t][h] = 0.0f;
    for (int i = 0; i < IK; i++) {
        const float kv = float(kp[i]);
#pragma unroll
        for (int t = 0; t < NT; t++)
#pragma unroll
            for (int h = 0; h < NIQ; h++) d[t][h] = fma(iq[(h * NT + t) * IK + i], kv, d[t][h]);
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < NIQ; h++) s += max(d[t][h], 0.0f);
        sc[size_t(t) * meta[1] + b] = s;
    }
"""


def idx_score(iq, block_keys, meta, *, ratio: int = 4):
    """Block scores of the indexer: ``sum_h relu(iq[h, t] . key[b])`` for every
    complete block ``b`` (mlx-lm's score without its constant 1 / sqrt(dim)).

    ``iq`` [heads, T, dim] f32 (``att_in``); ``block_keys``: the indexer cache's
    value buffer [..., rows, dim], the key of block ``b`` in row
    ``b * ratio + ratio - 1``; ``meta`` uint32 [2] = (cache length in front of
    this pass, rows // ratio). Returns [T, rows // ratio] f32; columns of blocks
    that are not complete yet are not written.
    """
    NIQ, T, IK = iq.shape
    nbc = block_keys.shape[-2] // ratio
    (sc,) = _kernel("idx_score", ["iq", "bk", "meta"], ["sc"], _IDX_SCORE)(
        inputs=[iq, block_keys, meta],
        template=[("T", block_keys.dtype), ("NT", T), ("NIQ", NIQ), ("IK", IK), ("RATIO", ratio)],
        grid=(max(256, -(-nbc // 256) * 256), 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(T, max(nbc, 1))], output_dtypes=[mx.float32])
    return sc


# One threadgroup of TG threads (32 simdgroups) per query. The scores are >= 0,
# so their bit patterns order like the values: a radix select over the 31 value
# bits (11 + 10 + 10, one histogram each) finds the K-th largest, then every
# thread writes the picks of its own contiguous chunk of blocks at the slot its
# predecessors leave it. Per round the threads only add their few keys to the
# histogram and one simdgroup scans it, so the kernel's latency is a handful of
# threadgroup barriers.
_IDX_SELECT = """
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint i = sgi * 32u + lane;              // thread of the group, in block order
    const uint t = threadgroup_position_in_grid.y;
    const uint p = meta[0] + t;                   // the query's position
    const uint nc = (p + 1u) / RATIO;             // complete blocks in its past (itself included)
    const uint K = min(uint(TOPK), nc);
    const device float* s = sc + size_t(t) * meta[1];
    device int* o = idx + size_t(t) * W;
    // unused picks, then the query's own block up to itself, then padding
    for (uint e = K * RATIO + i; e < uint(TOPK * RATIO); e += TG) o[e] = -1;
    for (uint e = uint(TOPK * RATIO) + i; e < uint(W); e += TG) {
        const uint tok = nc * RATIO + (e - uint(TOPK * RATIO));
        o[e] = (e < uint((TOPK + 1) * RATIO) && tok <= p) ? int(tok) : -1;
    }
    if (K == 0u) return;
    const uint ch = (nc + TG - 1u) / TG;
    const uint b0 = min(i * ch, nc);
    const uint b1 = min(b0 + ch, nc);

    constexpr uint NBIN = 2048u + 1024u + 1024u;
    threadgroup atomic_uint hist[NBIN];
    threadgroup uint sh_tau;
    threadgroup uint sh_need;
    threadgroup uint gt[TG / 32];
    threadgroup uint qt[TG / 32];
    for (uint j = i; j < NBIN; j += TG) atomic_store_explicit(&hist[j], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tau = 0u;        // the K-th largest key, found from its top bits down
    uint need = K;        // how many of the keys that share tau's bits so far are picked
    uint base = 0u;
    for (uint r = 0u; r < 3u; r++) {
        const uint bits = r == 0u ? 11u : 10u;
        const uint shift = r == 0u ? 20u : r == 1u ? 10u : 0u;
        const uint nbin = 1u << bits;
        for (uint b = b0; b < b1; b++) {
            const float v = s[b];
            const uint key = v > 0.0f ? as_type<uint>(v) : 0u;
            if (r == 0u || (key >> (shift + bits)) == tau)
                atomic_fetch_add_explicit(&hist[base + ((key >> shift) & (nbin - 1u))], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            // lane L counts bins [L * per, (L + 1) * per); the lane that holds the need-th key from the top finds its bin
            const uint per = nbin / 32u;
            uint c = 0u;
            for (uint j = 0u; j < per; j++) c += atomic_load_explicit(&hist[base + lane * per + j], memory_order_relaxed);
            const uint above = simd_sum(c) - simd_prefix_inclusive_sum(c);
            if (above < need && need <= above + c) {
                uint acc = above;
                uint bin = lane * per;
                for (uint j = per; j > 0u; j--) {
                    const uint cnt = atomic_load_explicit(&hist[base + lane * per + j - 1u], memory_order_relaxed);
                    if (acc + cnt >= need) {
                        bin = lane * per + j - 1u;
                        break;
                    }
                    acc += cnt;
                }
                sh_tau = (tau << bits) | bin;
                sh_need = need - acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tau = sh_tau;
        need = sh_need;
        base += nbin;
    }
    // need of the keys equal to tau are picked: the first ones
    uint g = 0u;
    uint q = 0u;
    for (uint b = b0; b < b1; b++) {
        const float v = s[b];
        const uint key = v > 0.0f ? as_type<uint>(v) : 0u;
        g += uint(key > tau);
        q += uint(key == tau);
    }
    uint slot = simd_prefix_exclusive_sum(g);
    uint eq = simd_prefix_exclusive_sum(q);
    const uint gs = simd_sum(g);
    const uint qs = simd_sum(q);
    if (lane == 0u) {
        gt[sgi] = gs;
        qt[sgi] = qs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0u; j < sgi; j++) {
        slot += gt[j];
        eq += qt[j];
    }
    slot += min(eq, need);
    for (uint b = b0; b < b1; b++) {
        const float v = s[b];
        const uint key = v > 0.0f ? as_type<uint>(v) : 0u;
        bool take = key > tau;
        if (key == tau) {
            take = eq < need;
            eq++;
        }
        if (take) {
#pragma unroll
            for (uint j = 0u; j < uint(RATIO); j++) o[slot * RATIO + j] = int(b * RATIO + j);
            slot++;
        }
    }
"""

IDX_TG = 1024    # threads of an idx_select threadgroup


def idx_select(scores, meta, *, topk: int = 512, ratio: int = 4, pad: int = 256):
    """The key positions each query attends to, from ``idx_score``'s scores.

    Query ``t`` is at position ``p = meta[0] + t``. Its picks are the ``topk``
    best of the blocks that lie completely in its past (ties: the earlier
    block), in position order, ``ratio`` positions each; then the positions of
    its own incomplete block up to ``p``. Returns int32 [T, W], W = (topk + 1) *
    ratio rounded up to a multiple of ``pad``; -1 marks no key (fewer than
    ``topk`` blocks, the rest of the own block, the padding).
    """
    T = scores.shape[0]
    W = -(-(topk + 1) * ratio // pad) * pad
    (idx,) = _kernel("idx_select", ["sc", "meta"], ["idx"], _IDX_SELECT)(
        inputs=[scores, meta], template=[("TOPK", topk), ("RATIO", ratio), ("W", W), ("TG", IDX_TG)],
        grid=(IDX_TG, T, 1), threadgroup=(IDX_TG, 1, 1), output_shapes=[(T, W)], output_dtypes=[mx.int32])
    return idx


# ------------------------------------------- attention over the selected keys
# mlx-lm's kernel for this (kernels.sparse_attention) runs one threadgroup per
# (query, kv head) over all picks: right for a prefill chunk of hundreds of
# queries, but a decode pass has 1-6, and two threadgroups per query leave most
# of the GPU idle (~0.23 ms per call, whatever the context length). Here every
# (query, kv head, chunk of picks) is a threadgroup that returns its part of
# the softmax (max logit, sum of weights, weighted values) and ``att_merge``
# joins the parts: ~0.05 ms for one query, ~0.115 ms for three, which is the
# rate the GPU reads scattered rows at (~110 GB/s).
#
# Two kernels compute the parts. "matrix" is mlx-lm's own source (its 8x8
# simdgroup_matrix products) with three edits: the threadgroup also selects one
# 256-pick block, the block loop covers only that block, and the unnormalised
# output and the softmax state are written instead of the normalised output.
# "lanes" is written in this file's style (a lane per 8 dims) and is ~1.8x
# slower; it is used when mlx-lm's source no longer matches the edits.

_SM_EDITS = [
    ("  const int tgid = threadgroup_position_in_grid.y;\n",
     "  const int chunk = threadgroup_position_in_grid.y % (TOPK / BLK);\n"
     "  const int tgid = threadgroup_position_in_grid.y / (TOPK / BLK);\n"),
    ("  for (int kb = 0; kb < TOPK; kb += BLK) {\n",
     "  for (int kb = chunk * BLK; kb < (chunk + 1) * BLK; kb += BLK) {\n"),
    ("""    const float inv = l[r] > 0 ? 1.f / l[r] : 0.f;
    device T* orow = out + ((long)(h0 + fm + 8 * r) * L + qi) * R + g * LATW;
    SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) {
      orow[F::out_col(c, fn)] = static_cast<T>(o.at(r, c) * inv);
    }
""", """    const long pr = ((long)(h0 + fm + 8 * r) * L + qi) * (TOPK / BLK) + chunk;
    device float* orow = out + pr * R + g * LATW;
    SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) {
      orow[F::out_col(c, fn)] = o.at(r, c);
    }
    if (g == 0 && fn == 0) {
      stat[pr * 2] = m[r];
      stat[pr * 2 + 1] = l[r];
    }
"""),
]
_SM = False     # False: not tried; None: mlx-lm's source does not take the edits


def _matrix_kernel():
    global _SM
    if _SM is not False:
        return _SM
    _SM = None
    try:
        from mlx_lm.kernels import sparse_attention as SA

        v, src = SA.SIMDGROUP_MATRIX, SA._SOURCE
        for old, new in _SM_EDITS:
            if src.count(old) != 1:
                return None
            src = src.replace(old, new)
        pragma = '_Pragma("clang loop unroll_count({})")'
        src = src.replace("QK_UNROLL", pragma.format(v.qk_unroll)).replace("PV_UNROLL", pragma.format(v.pv_unroll))
        tag = hashlib.sha1((src + SA._HEADER + v.header).encode()).hexdigest()[:10]
        _SM = mx.fast.metal_kernel(name=f"q4_att_sparse_matrix_{tag}",
                                   input_names=["q", "q_pe", "kv", "k_pe", "v", "idx", "scale"],
                                   output_names=["out", "stat"], header=SA._HEADER + v.header, source=src)
    except Exception:
        _SM = None
    return _SM


def _att_sparse_source(scale: float) -> str:
    return f"""
    constexpr int HD = 256;               // head dim = threads per threadgroup; CH picks per chunk
    constexpr int V = 8;
    constexpr int PL = CH / 32;           // picks per lane in the softmax
    constexpr float SCALE = {scale!r}f;
    const uint lane = thread_index_in_simdgroup;
    const uint sgi = simdgroup_index_in_threadgroup;        // 8 = G simdgroups
    const uint n = sgi * 32u + lane;
    const uint tgi = threadgroup_position_in_grid.y;
    const uint c = tgi % NC;
    const uint g = (tgi / NC) % NKV;
    const uint t = tgi / (NC * NKV);
    const size_t rows = meta[2];
    const device int* sp = sel + size_t(t) * W + c * CH;
    const device T* kbase = keys + size_t(g) * rows * HD;
    const device T* vbase = values + size_t(g) * rows * HD;
    threadgroup float lg[G][CH];          // logits, then the weights exp(logit - max)

    // Q.K^T: a simdgroup takes one pick at a time, lane L its key dims [8 L, 8 L + 8)
    float ql[G][V];
#pragma unroll
    for (int h = 0; h < G; h++)
#pragma unroll
        for (int i = 0; i < V; i++) ql[h][i] = float(q[((g * G + h) * NT + t) * HD + lane * V + i]);
    for (uint it = 0u; it < uint(CH) / 8u; it++) {{
        const uint pk = it * 8u + sgi;
        const int ix = sp[pk];
        float d[G];
#pragma unroll
        for (int h = 0; h < G; h++) d[h] = 0.0f;
        if (ix >= 0) {{
            const device T* kp = kbase + size_t(ix) * HD + lane * V;
#pragma unroll
            for (int i = 0; i < V; i++) {{
                const float kv = float(kp[i]);
#pragma unroll
                for (int h = 0; h < G; h++) d[h] = fma(ql[h][i], kv, d[h]);
            }}
        }}
#pragma unroll
        for (int h = 0; h < G; h++) {{
            const float sm = simd_sum(d[h]);
            if (lane == 0u) lg[h][pk] = ix >= 0 ? sm * SCALE : -INFINITY;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // softmax of the chunk: simdgroup h takes head h, lane L its picks [PL L, PL L + PL)
    {{
        const uint h = sgi;
        float l8[PL];
        float top = -INFINITY;
#pragma unroll
        for (int i = 0; i < PL; i++) {{
            l8[i] = lg[h][lane * PL + i];
            top = max(top, l8[i]);
        }}
        const float m = simd_max(top);
        float sm = 0.0f;
#pragma unroll
        for (int i = 0; i < PL; i++) {{
            const float w = l8[i] > -INFINITY ? metal::precise::exp(l8[i] - m) : 0.0f;
            lg[h][lane * PL + i] = w;
            sm += w;
        }}
        const float tot = simd_sum(sm);
        if (lane == 0u) {{
            const size_t e = ((size_t(g * G + h) * NT + t) * NC + c) * 2;
            stat[e] = m > -INFINITY ? m * M_LOG2E_F : -FLT_MAX;      // in log2 units, as mlx-lm's kernel
            stat[e + 1] = tot;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // P.V: thread n takes value dim n
    float o[G];
#pragma unroll
    for (int h = 0; h < G; h++) o[h] = 0.0f;
    for (uint pk = 0u; pk < uint(CH); pk++) {{
        const int ix = sp[pk];
        if (ix < 0) continue;
        const float vv = float(vbase[size_t(ix) * HD + n]);
#pragma unroll
        for (int h = 0; h < G; h++) o[h] = fma(lg[h][pk], vv, o[h]);
    }}
#pragma unroll
    for (int h = 0; h < G; h++) part[((size_t(g * G + h) * NT + t) * NC + c) * HD + n] = o[h];
"""


# part [heads, T, chunks, 256]: sum of 2^(logit - m) * value over a chunk's picks;
# stat [heads, T, chunks, 2]: m (the chunk's max logit, in log2 units; -FLT_MAX
# for a chunk without picks) and the sum of the weights.
_ATT_MERGE = """
    constexpr int HD = 256;
    const uint d = thread_position_in_grid.x;
    const uint th = thread_position_in_grid.y;    // head * T + t
    float top = -FLT_MAX;
    for (int c = 0; c < NC; c++) top = max(top, stat[(th * NC + c) * 2]);
    float z = 0.0f;
    float acc = 0.0f;
    for (int c = 0; c < NC; c++) {
        const float w = metal::precise::exp2(stat[(th * NC + c) * 2] - top);
        z = fma(w, stat[(th * NC + c) * 2 + 1], z);
        acc = fma(w, part[(size_t(th) * NC + c) * HD + d], acc);
    }
    a[th * HD + d] = static_cast<T>(acc / z);
"""

ATT_CHUNK = 128   # picks per threadgroup of the "lanes" kernel
_CONST: Dict[Tuple, mx.array] = {}


def att_sparse(q, keys, values, sel, meta, *, scale: float, impl: str | None = None, chunk: int = ATT_CHUNK):
    """Attention of each query over its selected rows of the KV cache.

    ``q`` [1, heads, T, 256] (``att_in``); ``keys`` / ``values``: the cache
    buffers [1, kv heads, rows, 256] (whole, not sliced: a slice would be
    copied); ``sel`` int32 [T, W] from ``idx_select`` (-1: no key; every query
    needs at least one); ``meta`` uint32 [3] with ``meta[2] = rows``. Returns
    the output [1, heads, T, 256] in ``q``'s dtype, as SDPA would. ``impl``:
    "matrix" or "lanes" (see above); default: "matrix" when available.
    """
    _, NH, T, HD = q.shape
    NKV, W, dt = keys.shape[1], sel.shape[1], q.dtype
    assert HD == 256 and NH == 8 * NKV and keys.dtype == dt == values.dtype
    km = _matrix_kernel() if impl in (None, "matrix") else None
    if impl == "matrix" and km is None:
        raise ValueError("att_sparse: mlx-lm's sparse attention kernel is not the one the edits were written for")
    if km is not None:
        assert W % HD == 0
        NC = W // HD
        unused = _CONST.setdefault(("unused", dt), mx.zeros((64,), dt))
        sc = _CONST.setdefault(("scale", scale), mx.array([scale], mx.float32))
        part, stat = km(
            inputs=[q.reshape(NH, T, HD), unused, keys.reshape(-1, HD), unused, values.reshape(-1, HD), sel, sc],
            template=[("T", dt), ("R", HD), ("RP", 0), ("TOPK", W), ("WN", 8), ("G", NH // NKV), ("KVH", NKV),
                      ("SEPV", True)],
            grid=(HD, T * NKV * NC, 1), threadgroup=(HD, 1, 1),
            output_shapes=[(NH, T, NC, HD), (NH, T, NC, 2)], output_dtypes=[mx.float32, mx.float32])
    else:
        assert W % chunk == 0 and chunk % 32 == 0
        NC = W // chunk
        part, stat = _kernel("att_sparse", ["q", "keys", "values", "sel", "meta"], ["part", "stat"],
                             _att_sparse_source(scale))(
            inputs=[q, keys, values, sel, meta],
            template=[("T", dt), ("NT", T), ("G", NH // NKV), ("NKV", NKV), ("NC", NC), ("W", W), ("CH", chunk)],
            grid=(HD, T * NKV * NC, 1), threadgroup=(HD, 1, 1),
            output_shapes=[(NH, T, NC, HD), (NH, T, NC, 2)], output_dtypes=[mx.float32, mx.float32])
    (a,) = _kernel("att_merge", ["part", "stat"], ["a"], _ATT_MERGE)(
        inputs=[part, stat], template=[("T", dt), ("NC", NC)],
        grid=(HD, NH * T, 1), threadgroup=(HD, 1, 1), output_shapes=[(1, NH, T, HD)], output_dtypes=[dt])
    return a
