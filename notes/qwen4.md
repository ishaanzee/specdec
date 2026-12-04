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

Run: `.venv/bin/python scripts/q4_chat.py` (k=3, vocab 32768), bench:
`.venv/bin/python scripts/q4_bench.py --compile --configs ar mtp:k=3:vocab=32768 --prompts all`.
Speculative output is the same model but not token-identical to plain decode:
verify batches (T=3/4) round differently in bf16 than T=1, so greedy paths
diverge after some tokens (same as any batched verify on this MoE).

## Next: hand-written Metal kernels (plan, 2026-12-04)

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
