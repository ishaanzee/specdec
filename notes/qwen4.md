# Qwen4-35B-A3B (uncensored) on the M3 Pro 36 GB

Model: `dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp` (oMLX oQ4e quant of
OpenUncensored/Qwen4-35B-A3B-Uncensored: refusals 2/100 thinking off, 1/100 on,
MMLU unchanged; experts 4-bit, attention/linear-attn/mixers/shared expert 8-bit,
lm_head 6-bit, n-gram table 4-bit g32; native MTP head kept). In models/qwen4-unc-oq4e,
tokenizer (tokenizer-compat from Qwen/Qwen4-35B-A3B) in models/qwen4-tok.
Needs mlx-lm PR #2140 (`pip install git+https://github.com/ml-explore/mlx-lm.git@refs/pull/2140/head`).

Code: `mlx_spec/qwen4.py`.

- n-gram table (20.5B rows, ~13 GB) stays on SSD: `NgramStore` memmaps the shards,
  16 rows per token, madvise(WILLNEED) prefetch (cold lookup 23 ms -> ~0.5-2 ms).
  GPU-resident weights 21 GB, peak ~22.5 GB.
- `mx.set_wired_limit` after load is required: without it macOS compresses/swaps
  the weights and a forward takes minutes.
- MTP head: e = fc_embedding(norm(embed(x))), h = fc_hidden(per-stream norm(H_multi)) + e,
  one sparse-attention decoder layer, mixer -> lm_head; chained steps feed the
  head's own multi-stream output. Norms are stored as w (scale 1 + w); grouped
  per-stream pre_fc_norm_hidden. Teacher-forced top-1 0.725.
- Rollback: GDN replay (as Qwen3.8), PLE conv window + n-gram history sliced,
  attention CacheList trim. Rollback error is at the level of batch-shape noise.
- `compile_layers`: per-layer mx.compile, bit-identical, CPU graph build 5.2 -> 2.5 ms.
- Tried, no gain: fusing GDN in-projections, fused MoE gate+up gather_qmm,
  chunked async_eval.

Per-token GPU time at T=1 is ~43 ms vs ~31 ms bandwidth floor (2.85 GB at ~92 GB/s,
the qmv kernel ceiling here). Gap = small-op latency (router, shared expert,
hc mixers, attention extras); next lever would be custom Metal kernels.

## Results (256 tokens, greedy, thinking off, 6 prompts, compiled; results/qwen4/r5_full.jsonl)

gaze.py was running (costs ~20-25%; with it stopped: ar 27.4, mtp k=2 44.9 on code/math).

| config | mean tok/s | range |
|---|---|---|
| plain decode (ar) | 24.8 | 24.2-25.3 |
| mtp k=2 vocab 32768 | 43.1 | 32.2 (prose) - 51.2 (code_edit) |
| mtp k=3 vocab 32768 | 44.6 | 33.4 (prose) - 50.9 |

Run: `.venv/bin/python scripts/q4_chat.py` (kernels, k=2 gated, vocab 32768), bench:
`.venv/bin/python scripts/q4_bench.py --compile --settle 45 --repeat 3 --configs ar:fast=1 mtp:k=2:conf=0.35:vocab=32768:fast=1 --prompts all`.
Speculative output is the same model but not token-identical to plain decode:
verify batches (T=3/4) round differently in bf16 than T=1, so greedy paths
diverge after some tokens (same as any batched verify on this MoE).

## Hand-written Metal kernels (2026-12-04)

Code: `mlx_spec/q4_kernels.py` (kernels), `mlx_spec/q4_fast.py` (per-layer wiring,
`install(spec)`), `tests/test_q4_kernels.py` (17 tests, random weights, no checkpoint).
Used for passes of T <= 6 rows (decode, verify, draft head); prefill keeps the stock path.

### What was measured first (12 real layers, M3 Pro, 18 GPU cores)

- Raw read ceiling ~130 GB/s (a kernel that only sums words), not the ~92 GB/s
  assumed before. MLX's own qmv reaches 115-127 GB/s on the big matrices.
- One `mx.eval` costs ~140 us by itself: microbenchmarks of a few ops must subtract it.
- An independent dispatch costs 2-3 us; a dispatch that depends on the previous
  one (memory barrier) 3-6 us more. Independent dispatches overlap, so timing
  N copies of one kernel in one eval understates its cost in a real chain.
- A stock linear-attention layer took ~700 us for ~540 us of reads at 125 GB/s.
  The 160-350 us on top (depending on machine load) was: router matmul at 15 GB/s
  (float32 gemv of a bf16 weight, 53 us for 1 MB), shared expert at 56-75 GB/s,
  a / b matvecs ~10 us each for 32 rows, and ~60 small dependent ops.
- A kernel stays memory-bound up to roughly 5-8 lane-operations per weight byte;
  a matrix with few rows (mixer down, 260 x 8192) needs its K range split over
  several simdgroups or the GPU is mostly idle.

### Kernels (11 dependent stages per linear layer instead of ~60 ops)

    hc_down -> hc_up -> [gdn_in | in_proj_z] -> gdn_rec -> gdn_out
            -> hc_down -> hc_up -> moe_in -> moe_route -> moe_expert_in -> moe_out

- All compute in fp32 and round only stored bf16 values, so they are closer to an
  fp32 reference than the stock bf16 ops (max error ~2e-3 vs ~6e-3 of max). Logits
  differ from the stock path by the stock model's own batch-shape noise (~1.0-1.5).
- `gdn_rec` keeps the state arithmetic of mlx-lm's packed kernel bit for bit.
- Verify rows share experts: 4 consecutive tokens route to 20.8 distinct experts
  of 32 on real text (k=2: 12.9/16, k=3: 17.1/24). `moe_expert_in_u` reads each
  distinct expert once (272 -> 215 us per layer at T=4). The down half needs no
  union kernel: `moe_out` loops over the tokens inside a simdgroup and the repeated
  rows come from the GPU cache (a union version with the weights held in registers
  was slower).
- Rollback folded into the next pass (`replay` variants of `gdn_in` / `gdn_rec`):
  a partly rejected pass no longer needs a replay pass over all 30 states;
  bit-identical to the explicit rewind, ~2 ms per rejected round.
- Tried, slower: applying the residual inject on the fly inside the mixer kernels
  (a bf16 round trip per element in every simdgroup); `hc_down` with more than 8
  simdgroups per row group (no change).

### Drafting

- MTP head acceptance by depth (6 prompts, k=5): 81% / 46% / 16% / 4% / 1%.
  Each extra verify row costs ~5 ms of expert reads, so the old fixed k=3 was too
  deep. Now k=2 and the second draft only if the head's cumulative top-1
  probability is >= 0.35 (`Q4MTPDrafter(conf=0.35)`); the probability is calibrated
  (first draft: 97% accepted at >0.9, ~40% at 0.4-0.6).
- `Q4LookupMTP`: prompt lookup (copy up to 5 tokens after the last occurrence of
  the last 3-8 tokens) when its running accepted length is >= 1.9, else MTP.
  Helps code edits (lookup fires on 47% of positions there, 3.4 of 5 accepted),
  hurts summaries a little; opt-in (`q4_chat.py --lookup`, bench config `lmtp`).

### Results

200 tokens, greedy, thinking off, 6 prompts, `--compile --settle 45 --repeat 3`
(best of 3 per prompt; results/qwen4/k2.jsonl; gaze.py and other background load
still running, so compare within the table).

| config | mean tok/s | range | vs stock |
|---|---|---|---|
| plain decode, stock ops | 32.0 | 31.8-32.3 | |
| plain decode, kernels | 36.5 | 35.5-37.9 | +14% |
| mtp k=3, stock ops (previous best) | 47.1 | 36.3 (prose) - 58.1 (code_edit) | |
| mtp k=3, kernels | 51.9 | 38.4 - 60.2 | +10% |
| mtp k=2 conf 0.35, kernels (default now) | 57.0 | 44.9 (prose) - 65.4 (code_edit) | +21% |
| lookup + mtp k=2 conf 0.35, kernels | 55.2 | 45.0 - 64.9 | +17% |

Per step, interleaved A/B on the full model (min of 30): T=1 34.0 -> 27.0 ms
(kernels + async build overlap), T=4 45.5 -> 41.2 ms, T=4 with 2 rows rejected
49.0 -> 42.9 ms. Outputs diverge from stock plain decode at near-ties, as the stock
speculative path already did (first difference at 8-200 of 200 tokens, same
spread for stock mtp).

### Left on the table

- Verify at T=4 is still ~41-47 ms vs ~27 ms at T=1: 5-7 ms per extra row where
  the distinct-expert reads alone are ~3 ms. The mixers and `gdn_in` grow with T
  (ALU: one fma per weight per row); an MMA formulation like `qmm_kernel.py`
  would make them flat in T (~1.3 ms per verify for the mixers).
- Attention layers still use mlx-lm's attention op (~1 ms of glue per pass).
- The n-gram lookup (1.3 ms at T=4, CPU + SSD) runs while the GPU has nothing to do.
- Benchmarks on this machine swing 20% with background load (Spotlight, Chrome,
  other agents) and for ~30 s after the 22 GB load while macOS swaps other apps
  out: use `q4_bench.py --settle 45 --repeat 3`.

## Kernel plan as written before the work (2026-12-04)

Measured T=1 block times (40 layers, isolated): MoE 12 ms (floor 7.6), attention
6.1 (3.3), hc mixers 5.6 (3.9), GDN 12.5 (11.7), lm_head 5.0 (4.5). Verify at
T=3 adds ~10 ms, mostly MoE expert reads (SwitchGLU 1.8 -> 4.3 ms per 10 layers).

Candidates, biggest gap first:
1. MoE block in 1-2 kernels: router matvec + top-8 + softmax + shared-expert
   gate/up + silu, then expert gate/up/down via gather; T<=4 rows sharing weight
   reads (union of experts across the verify rows).
2. GatedResidual (hc mixer): rmsnorm per stream + down matvec + silu + up matvec +
   sigmoid + weighted stream mean + inject, fused (80 per token, ~70 us each now).
3. Attention extras: q/k norm + rope + gate + indexer for short contexts.
Validate each kernel against the eager module (max |diff| and greedy outputs),
benchmark with scripts/q4_bench.py --compile, and close gaze.py for clean numbers.
