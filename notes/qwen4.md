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

### Left on the table (after round 1)

- Verify at T=4 is still ~41-47 ms vs ~27 ms at T=1: 5-7 ms per extra row where
  the distinct-expert reads alone are ~3 ms. The mixers and `gdn_in` grow with T
  (ALU: one fma per weight per row); an MMA formulation like `qmm_kernel.py`
  would make them flat in T (~1.3 ms per verify for the mixers).
- Attention layers still use mlx-lm's attention op (~1 ms of glue per pass).
- The n-gram lookup (1.3 ms at T=4, CPU + SSD) runs while the GPU has nothing to do.
- Benchmarks on this machine swing 20% with background load (Spotlight, Chrome,
  other agents) and for ~30 s after the 22 GB load while macOS swaps other apps
  out: use `q4_bench.py --settle 45 --repeat 3`.

## Round 2: fewer bytes, fused attention, one sync per round (2026-12-04, evening)

### Where a pass stood after the kernels

- Per kernel, cost grows very little with verify rows (hc_down +1 us per extra
  row, gdn_in +5, gdn_out +2, moe_in +4; `scratchpad t_ser2`): the marginal cost of
  a verify row is the expert reads, ~122 us per row per layer when rows share no
  experts, i.e. ~5 ms per row, 6.6-7.3 ms in real rounds on a busy machine. With
  k <= 2 rows share little (12.9 distinct experts of 16), so this is inherent.
- A linear layer chain ran at 547 us against 538 us of reads at 125 GB/s: at the
  memory floor. What was left was bytes.

### Requantizing the dense matrices (`qwen4.requantize`, `--dense`)

The checkpoint gives 8 bits to everything outside the experts. That is 2 GB of
a 33 GB file but 1.87 of the 2.85 GB read per token (gated-delta projections
1.07, mixers 0.36, attention 0.30, shared expert 0.13). Requantized in memory
from the 8-bit values at load (a few seconds); kernels read 4/5/6/8-bit, group
32/64/128 (`q4_unpack8`).

Quality, 9690 tokens of prose + code, against the original evaluated in one
256-token pass (paired dNLL, +- 1 standard error):

| variant | bytes/token | dNLL | top-1 agreement | KL |
|---|---|---|---|---|
| same weights, 64-token passes (numerical noise of the bf16 model) | | -0.35% +- 0.24% | 93.8% | 0.017 |
| gdn=6, att=6, shared=6 | -351 MB | -0.43% +- 0.31% | 92.4% | 0.030 |
| all=6 (default in q4_chat) | -436 MB | +0.01% +- 0.35% | 91.5% | 0.038 |
| gdn=5, att=5, shared=6 | -512 MB | +0.40% +- 0.38% | 90.4% | 0.042 |
| gdn=5, att=5, hc=6, shared=6 | -598 MB | +0.69% +- 0.40% | 90.4% | 0.046 |
| gdn=5, att=4, hc=6, shared=6 | -633 MB | -0.03% +- 0.47% | 88.4% | 0.068 |

The output head (413 MB per pass, 3.28 ms at 6 bits, memory-bound in MLX's own
kernel: 2.76 ms at 5 bits, 2.34 at 4) is not worth lowering: `head=5` alone is
+0.35% +- 0.12% (a small but real loss, the head acts on the logits directly),
`all=6,head=4` +1.33% +- 0.41%. Available as `--dense all=6,head=5`.

Single groups on 4080 tokens: the mixers are the sensitive ones (hc 4-bit g64
+39.5% ppl, 4-bit g32 +6.5%, 5-bit +1.9%); gdn / att / shared at 4-bit g32 are
within +1%; lm_head 5-bit +0.6% (KL 0.007), everything at 5-bit +2.5%, at 4-bit
g32 +11%. The model disagrees with itself on 6% of top-1 tokens between batch
shapes, so "all=6" is a perturbation about twice that noise with no measurable
perplexity change. Speed per linear layer: 547 -> 486 us (6-bit), 461 us (5-bit).
The first 5/6-bit unpack used 64-bit shifts and lost most of the gain; the
32-bit version is what `q4_unpack8` has now.

### Fused attention (`att_in`, `att_out`)

q/k/v/indexer-key projections + q/k RMS norm + RoPE in one dispatch, gate *
o_proj + inject in another, MLX's SDPA and caches in between (falls back to the
stock op past the indexer's 2048-token budget). An attention layer went 586 ->
557 us at T=1 (453 us of reads). The first version held 8 rows per simdgroup
for all tokens and was slower than MLX's own projection (81 vs 112 GB/s); two
passes of 4 rows fixed it. The position input is an array, which the fused
loop below needs.

### One sync per round (`Q4FusedMTP`, `fused_generate`)

Accept/reject and the next round's drafts are computed on the GPU in the same
graph as the verify pass: the head runs over all T rows with the target's own
tokens, row n (an array) gives the first draft, the chained step takes its
position and visible context from n. Token-identical to the classic loop on
4 prompts x 160 tokens, +1.5% tok/s. Greedy only; needs the context under
the head's 2048-token fused-attention budget (q4_chat falls back otherwise).

Lookup on top of it (`lookup=True`: when the continuation of the last 3-8
tokens starts with the head's first draft, send up to 5 copied tokens, depth
chosen from tracked acceptance and the ~22% cost of a row): 51.3 -> 51.1 tok/s
on the bench prompts, so off by default; it only pays on long copied spans.

### Results

200 tokens, greedy, thinking off, 6 prompts, `--compile --settle 45 --repeat 3`
(best of 3; results/qwen4/k3_*.jsonl). Spotlight was indexing at 100% CPU
throughout, so everything is ~15% below the round-1 table (there: plain kernels
36.5, mtp k=2 gated 57.0); compare within this table.

| dense matrices | config | mean tok/s | range |
|---|---|---|---|
| 8-bit (checkpoint) | plain decode, stock ops | 26.7 | 26.5-26.8 |
| 8-bit | plain decode, kernels | 31.4 | 31.1-31.5 |
| 8-bit | mtp k=2 conf 0.35, classic loop (round-1 default) | 48.0 | 38.6-53.7 |
| 8-bit | mtp k=2 conf 0.35, fused loop | 48.6 | 39.3-54.2 |
| 6-bit (`all=6`) | plain decode, kernels | 35.0 | 34.8-35.1 |
| 6-bit (`all=6`) | fused loop (default now) | 51.1 | 39.6 (prose) - 59.4 (code_edit) |
| `gdn=5,att=5,hc=6,shared=6` | plain decode, kernels | 36.9 | 36.7-37.0 |
| `gdn=5,att=5,hc=6,shared=6` | fused loop | 52.4 | 41.7-61.2 |

Real rounds of the fused loop at `all=6`: 31.6 ms with no draft, 38.9 with one,
46.2 with two: 7.3 ms per verify row on this machine state against a ~29 ms
pass. Draft vocabulary: 7.3% of generated tokens have ids >= 32768 and could
never be drafted; 65536 rows leaves 2.0% (50.4 -> 51.4 tok/s, default now),
98304 costs more than it gains. The confidence gate is flat around its
optimum: with the measured costs (31.6 ms base, 7.3 ms per row) thresholds
0.35-0.55 are within 0.4%, gating the first draft or a gated third one +0.6%.

In-chain cost of a linear layer's parts at T=1 (ablation, 8-bit, us per layer
against reads at 125 GB/s): mixers 89 (72), MoE 154 (148), gated-delta 328 (319).
The linear layers are within 6% of the read floor; the kernels are done there.

What bounds it now: the bytes of a pass (2.58 GB at `all=6`: gated-delta
projections 32%, experts 22%, output head 16%, mixers 11%, attention 9%) and
the MTP head's accuracy (81% / 46% at depth 1 / 2) against 14 MB of expert
reads per verify row per layer. Kernel-side leftovers are each ~1%: attention
layers at 557 us vs 453 us of reads, the 0.9 ms draft-head logits per step.

## Server for opencode / Ollama clients (2026-12-04, night)

`mlx_spec/q4_server.py` (`scripts/q4_serve.sh`, port 8082): `server.py`'s HTTP
layer (OpenAI chat / completions, SSE, Qwen XML tool calls -> `tool_calls`,
exact speculative sampling) on a `Q4Engine`, plus Ollama's `/api/*` so the
`ollama` CLI and Ollama clients can use it (`OLLAMA_HOST=127.0.0.1:8082 ollama
run qwen4`). opencode: provider `qwen4-local` in `~/.config/opencode/opencode.jsonc`
(backup `opencode.jsonc.before-qwen4`), `opencode -m qwen4-local/qwen4`.

- Classic MTP loop (k=2, confidence gate, 65536-row draft head), kernels, `all=6`;
  not the fused one-sync loop, which needs the context under 2048 tokens.
- Prompt cache: snapshots of the gated-delta states (~65 MB) before the last
  `<|im_start|>`, at the end of the prompt, at the end of the generation, and a
  kept one at the first user turn (the end of system prompt + tools). Two slots,
  because opencode sends a small title request with a different prompt between
  its agent requests; a reuse of fewer than 32 tokens does not claim a slot.
- Measured with opencode 1.19.3 (11.2k-token prompt): first read 25 s (442 tok/s),
  later turns 0.2-0.6 s, a new session 0.2 s (11211 of 11237 tokens cached),
  generation 48-58 tok/s with tool calls. 37-47 tok/s at 2k-22k tokens of context.
- Three things had to be fixed for long prompts:
  - n-gram rows through the memory maps are one page fault at a time once the
    weights are wired (16384 cold rows: 14 s); `pread` from 16 threads: 0.36 s.
    Prefill went from 73-100 to ~400 tok/s.
  - MLX's buffer cache (wired) grew by GBs during long prefills, the machine
    swapped and requests stalled ~40 s; `mx.set_cache_limit(1 GB)`.
  - The output head ran on every prefill row (0.23 s per 1024); now the last only.
- `tests/smoke_q4_server.py` checks chat, streaming, tool calls, the cache cases
  and the Ollama endpoints against a running server.

## Long prompts (2026-12-05)

Reading a prompt got slower the longer it was (479 tok/s for a 512-token chunk
at 0.5k of context, 394 at 12k, 284 at 29k), the server refused prompts over
32768 tokens, and with a long conversation cached a request after an idle minute
waited about a minute. Four causes:

- **The model was in training mode.** `qwen4.load` builds the model itself and
  never called `model.eval()` (mlx-lm's `load` does). In training mode
  mlx-lm's attention skips its sparse prefill kernel (`kernels/sparse_attention`,
  each query over its 2052 selected keys) and runs masked dense attention over
  the whole context, so the 10 attention layers cost 101 ms per 512-token chunk
  at 0.5k, 412 ms at 12k and 896 ms at 29k (now 106 / 177 / 220 ms). `load`,
  `load_mtp_head` and `Q4Spec` now set eval mode; `scripts/q4_check.py` asserts it.
  Outputs: identical up to 2048 tokens of context; past it the two paths agree
  on the top token for 96.4% of 3088 positions (the model's own batch-shape
  noise floor is 93.8%), KL 0.005, NLL 1.4683 vs 1.4670.
- **The GPU waited for the n-gram table.** A 512-token chunk needs 8192 table
  rows = 24576 small SSD reads, 0.13-0.19 s cold (bound by the SSD) out of a
  1.07 s chunk, and the table is needed at layer 1. `Q4Spec.ahead` starts the
  next chunk's read while the GPU runs the current one. From Python threads that
  made prefill slower (460 vs 484 tok/s): 16 threads in the interpreter take the
  GIL from the thread that builds the graph. `q4_io.py` does the reads in C on a
  GCD queue (compiled once with `cc` into `~/.cache/mlx_spec`; warm rows 18 ms
  instead of 104 ms, the Python path stays as the fallback).
- **KV buffers grew 256 tokens at a time**, each growth copying them whole
  (1.7 GB of copies per 256 tokens at 64k). Now 4096 (`qwen4.KV_STEP`).
- **macOS compressed the idle model.** MLX's wired limit only holds while the
  GPU is busy: about a second after the last pass the buffers are unwired, and
  with 23-24 GB of model next to 12 GB of other apps on a 36 GB machine they are
  compressed within seconds. The next request then waited 9 s (22 GB, standalone)
  to 53-66 s (server with a 53k-token conversation) before its first pass. A
  one-element GPU op every 0.5 s keeps everything wired (next pass 0.04 s; every
  5 s: 0.5 s). The server's worker does that for `--keep-warm` seconds after the
  last request (default 1800; -1 always, 0 never).

Result, same machine and day:

| | before | after |
|---|---|---|
| 512-token chunk at 0.5k / 12k / 29k of context, eval mode alone | 479 / 394 / 284 tok/s | 479 / 458 / 450 tok/s |
| prefill by segment, all fixes: up to 8k / 8-16k / 16-31k | 391-443 / 384 / 274-341 tok/s | 491-511 / 511 / 483 tok/s |
| opencode's 11.26k-token prompt, first read | 25 s (442 tok/s) | 22.0 s (513 tok/s) |
| 16.5k-token prompt through the server | ~41 s (from the segment rates) | 32.6 s (504 tok/s) |
| 51.7k-token prompt | refused (limit 32768) | 106 s (488 tok/s) |
| follow-up after 150 s idle, 52k conversation cached | 53-66 s to the first token | 0.19 s |

Past 31k prefill runs at 458 tok/s (31-64k segment). Decode barely depends on the context: a 3-row pass is 36.2 ms at 1.5k,
39.5 ms at 16k, 40.9 ms at 64k (attention caches padded with random rows); the
server generated 49-52 tok/s at 5-16k and 44-49 tok/s at 52k.

- `--max-context` is now 65536 (opencode's entry too). Memory is 28 KB per token
  of context (keys, values and indexer keys of 11 attention caches): 1.5 GB at
  53k, 23.1 GB active in total. The slots together hold at most `--max-context`
  tokens (the least recently used other conversation is dropped), and the
  buffer cache is cleared after a long read.
- What is left in prefill is compute: a chunk is ~3.0 TFLOP (experts 1.03, the
  gated-delta projections 1.03, mixers 0.35, attention 0.46, shared expert 0.13)
  and runs at ~2.9 TFLOPS; a plain fp16 GEMM on this GPU reaches 5.8.
- What was left in decode at long context: the attention layers past the 2048-token
  budget ran mlx-lm's ops (indexer scores, top-k, gather) instead of `att_in` /
  `att_out`, +0.33 ms per layer on a 3-row pass (~8%). Done on 2026-12-07, next
  section.
- `tests/long_q4_server.py`: documents of 6k / 20k / 60k tokens with a planted
  fact near the start; checks the answer, that reading speed holds with length
  and that the follow-up is cached. `tests/test_q4_io.py`: the C reader.

## Decode past the indexer budget (2026-12-07)

Past 2048 tokens every attention layer picks, per query, the 512 best-scoring
blocks of 4 keys and attends to those 2052 keys. `q4_fast._Att` now does that
with three kernels between `att_in` (which also gives the indexer's queries)
and `att_out`: `idx_score`, `idx_select`, `att_sparse`.

Where the stock path's time went, by removing parts inside whole passes at 16k
(the instrument that agreed with reality; see below):

| per attention layer, 16k context | T=1 | T=3 |
|---|---|---|
| mlx-lm's sparse path, over the dense path at 1.5k | 0.17 ms | 0.25 ms |
| new: block scores + top-512 | 0.02 ms | 0.02 ms |
| new: attention over the picks | 0.055 ms | 0.09 ms |

- mlx-lm's `indexed_attention` runs one threadgroup per (query, kv head) over
  all 2304 picks: 2-6 threadgroups in a decode pass, ~0.23 ms as a step of a
  pass whatever the context, with most GPU cores idle. (For one query mlx-lm
  gathers the rows and calls SDPA instead.) `att_sparse` runs mlx-lm's
  own kernel source with three edits, so that every (query, kv head, 256-pick
  block) is a threadgroup that returns its part of the softmax, and a small
  kernel merges the parts: 49 us for one query, ~110 us for three, which is
  the rate this GPU reads scattered rows at (~110 GB/s; three queries read
  three sets of rows). A kernel in this repo's own style (a lane per 8 dims) is
  the fallback if mlx-lm's source changes: 86 / 206 us.
- Top-512 of up to 16k scores: the scores are >= 0, so their bit patterns sort
  like the values; one threadgroup of 1024 threads per query does a radix
  select (11 + 10 + 10 bits, one histogram each, one simdgroup scans it) and
  then every thread writes the picks of its own chunk of blocks at the slot
  its predecessors leave. Picks come out in position order; equal scores go to
  the earlier block.
- Two measuring mistakes worth remembering. Timing n independent calls in one
  eval gave 32 us for mlx-lm's kernel that costs 230 us as a step of a pass:
  independent dispatches overlap on the GPU, dependent ones do not. A chain
  where each call's output is the next one's input (scratch `klat.py`)
  reproduced the in-pass cost. And `buffer[0]` on a cache buffer copies it
  (130 MB per layer at 64k: passes went from 28 to 48 ms); `squeeze(0)` /
  passing the whole buffer does not.

Whole passes on a quiet GPU, attention caches padded with random rows, min of
36 (ms; stock = mlx-lm's sparse attention between the same mixer / MoE kernels):

| context | pass | stock | kernels | |
|---|---|---|---|---|
| 16k | 1 row | 25.49 | 24.34 | -4.5% |
| 16k | 3 rows | 38.38 | 36.51 | -4.9% |
| 16k | MTP head step | 4.22 | 3.98 | -5.7% |
| 64k | 1 row | 26.90 | 24.88 | -7.5% |
| 64k | 3 rows | 40.35 | 37.28 | -7.6% |
| 64k | MTP head step | 4.37 | 4.00 | -8.5% |

A 1-row pass at 1.5k (dense attention) is 23.9 ms and a pass with both the
selection and the attention removed is 23.5 ms at 16k and at 64k, so what is
left over the short-context pass is the attention's row reads (0.55 / 0.9 ms
per pass for 1 / 3 rows) and the selection (0.2 ms at 16k, more at 64k, where
`idx_score` reads 4 MB of block keys per layer).

Generation through the engine on a cached conversation, the two paths
alternating in one process (GPU ~40% busy with other apps, so only the ratio
counts): 41.2 -> 46.5 tok/s at 17k and 38.9 -> 44.2 tok/s at 60k. About half
of that is the passes (47.6 -> 44.6 and 53.3 -> 50.2 ms per round); the other
half is that the slightly different numerics happened to produce text with
more accepted drafts in these runs (77 vs 80 and 72 vs 77 rounds for 160
tokens), which is chance.

Outputs: teacher-forced on this repo's text from 2040 and 6000 tokens, 240
positions each, mixed pass sizes: top-1 agreement with the stock path 95.8% /
97.1%, KL 0.009 / 0.007, NLL 1.6887 vs 1.6955 and 1.3565 vs 1.3601. The stock
path against itself with another pass size: 95.4% / 97.5%, KL 0.009 / 0.006.
`Q4_SPARSE=0` switches back to mlx-lm's attention for comparisons.

## Draft head: headroom and a published chain-tuned head (2026-12-07)

Diagnostic (scratch `headroom.py`): teacher-forced over 6 prompts x 300 tokens
of the model's own greedy text, where does the main model's token rank in the
head's prediction, at depth 1 and at later depths given that the earlier drafts
were right; ranks over the full output layer.

| top-1 at draft depth | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| checkpoint's head | 84.3% | 50.3% | 24.4% | 16.5% |
| chain-tuned head | 83.3% | 72.3% | 62.8% | 58.0% |
| checkpoint's head where the main model is >= 0.9 sure | 96.4% | 63.2% | 31.2% | 21.2% |
| chain-tuned head, same positions | 95.8% | 88.7% | 79.3% | 73.3% |

- Depth 1 is near its ceiling: its misses are where the main model is unsure
  (only 2.3% of positions are misses with the main model >= 0.9 sure). The
  stock head's weakness is the chained steps: at depth 2 it misses 24% of
  positions where the main model is >= 0.9 sure. By task, depth 1: code 96%,
  math 95%, edit 91%, explain 87%, summary 72%, prose 64%.
- Others had found and fixed the same thing. The head here is
  zjj1993/Qwen4-35B-A3B-oQ4e-mtp-ChainTuned (v3, Apache-2.0; code in
  zengjiajun0623/qwen4-mtp-chaintune): self-distilled on ~3K prompts, trained on
  K chained steps with the experts frozen, so only 57 MB of `mtp.*` tensors
  differ from the oQ4e checkpoint ours derives from. `scripts/q4_fetch_head.py`
  reads just those tensors out of the remote shards (range requests) into
  `models/mtp-heads/qwen4-chaintuned-v3.safetensors`; `qwen4.load_mtp_head`
  puts them over the checkpoint's when the file exists (`--mtp-head stock` in
  the server keeps the checkpoint's). It was trained against the original
  trunk, ours is abliterated and requantized at 6 bits; the table above is on
  ours, so the mismatch is small.
- Generation, 4 prompts x 240 tokens, heads alternating in one process, best
  of 2 (tok/s mean; prose / explain / code / edit):

| head, drafts, gate | mean | by prompt | tokens per round |
|---|---|---|---|
| checkpoint's, k=2, 0.35 | 49.2 | 40.5 / 48.0 / 54.3 / 54.1 | 1.69 / 2.09 / 2.45 / 2.42 |
| chain-tuned, k=2, 0.35 (default now) | 52.9 | 42.4 / 52.6 / 59.3 / 57.2 | 1.76 / 2.33 / 2.76 / 2.64 |
| chain-tuned, k=3, 0.6 | 52.0 | 39.2 / 52.8 / 59.4 / 56.4 | 1.62 / 2.53 / 3.12 / 2.79 |
| chain-tuned, k=4, 0.7 | 52.9 | 41.4 / 52.0 / 61.0 / 57.1 | 1.71 / 2.50 / 3.29 / 2.96 |
| checkpoint's, k=3, 0.35 | 46.4 | 37.6 / 43.5 / 51.1 / 53.2 | (earlier run) |

  +7.5% at k=2 with the same text on all four prompts. Deeper drafts raise the
  tokens per round (code 2.76 -> 3.29) but not the speed: a verify row costs
  ~7.3 ms here and a head step ~4 ms, so a third draft has to be right well
  over half the time. Machines with faster rows gain from depth 3-4 (the
  author reports +6 / +13% at T=1 on an M5 Ultra, others +19-27% at depth 3).
- Other leads from the same search, not tried: a clustered output layer for
  the draft steps (FlashHead: k-means over the output rows, score centroids
  first; +3-7% reported for this model at 3 drafts, our draft logits are 0.9 ms
  of a ~4 ms step); prompt-lookup drafts in the server for copy-heavy agent
  turns (1.6x reported on coding-agent turns elsewhere; `Q4LookupMTP` exists
  for chat only); the deduplicating expert kernel may lose to the per-row one
  below ~5 rows per pass (arXiv 2610.34440; ours dedups from 2 rows); training
  further on this trunk from the tuned head (FastMTP recipe).

## Prompt lookup in the server (2026-12-07)

Agent turns copy: a rewritten file, an edit tool's old / new strings, quoted
code. `mlx_spec/lookup.py`: `SuffixLookup` finds the longest earlier occurrence
of the text's end (3 to 32 tokens; one vector compare over the context, 14 us
at 60k tokens, 3.6 ms to index a 60k prompt) and proposes what followed;
`LookupPolicy` decides per round.

- Entering a copy: the head makes its first draft as always; if it equals the
  first copied token, the copy is sent instead of the head's second draft when
  its expected tokens per time are higher. Acceptance of the i-th copied token
  is tracked per kind of match (short, >= 12 tokens, streak) and every proposal
  is scored against what was emitted, sent or not, so text where lookup fails
  costs nothing to find out.
- In a streak (the last proposal was right in everything checkable and this
  one continues at the same source) the head is not asked at all; its rows are
  fed in one batch when the streak ends.
- The 6-row cliff. A pass cost 28.7 / 35.2 / 41.8 / 47.9 / 57.9 / **86.2** ms
  for 1-6 rows (GPU ~40% busy): `gdn_in` went from 378 to 751 us and `gdn_out`
  from 229 to 352 us (call + sync) between 5 and 6 rows, and `att_in` /
  `att_out` have the same inner loop. With the inputs and accumulators of 6
  tokens live they ran out of registers. From 6 rows on they now take the
  tokens in groups (`q4_kernels.TOKEN_CHUNK`: 3 + 3, weights unpacked once per
  group; `att_in` also stores each pass's 4 rows instead of holding 8 per
  token): `gdn_in` 437 us at 6 rows. At 5 rows one group stays faster (378
  against 493 us for 3 + 2).
- Pass times after that, quiet GPU: 25.6 / 31.0 / 35.3 / 41.7 / 49.3 / 58.1 ms
  for 1-6 rows, and 70.7 / 75.3 ms for 7 / 8 (with `MAX_T` raised in a test).
  A row costs more the more there are (6 ms for the 2nd, ~9 for the 6th: 0.5 GB
  of expert reads each, plus the matvecs' per-token work), so a copy that is
  always right gets 5 / 49.3 = 101 tokens per second of passes at 5 rows, 103
  at 6 and 106 at 8. Lookup depth is 5 drafts (`MAX_T` = 6); going to 8 rows is
  not worth the kernel variants.

400 tokens, lookup off / on alternating, best of 2, chain-tuned head, quiet GPU:

| turn | off | on | tokens per round | lookup drafts accepted |
|---|---|---|---|---|
| rewrite a 95-line file with a rename | 71.5 | 93.3 (+31%) | 2.99 -> 5.56 | 319/322 |
| edit tool reply (old_string / new_string) | 66.5 | 73.8 (+11%) | 2.96 -> 3.36 | 160/202 |
| review with quoted lines | 56.5 | 58.6 (+4%) | 2.26 -> 2.35 | 70/80 |
| quote + explain | 60.6 | 61.3 (+1%) | 2.42 -> 2.45 | 33/54 |
| six turns that do not copy | 45.7-66.6 | -4% to +11% | unchanged | 29/74 in total |

The turns that do not copy differ by run-to-run noise: the prose turn had no
lookup round at all and measured +10%, and four of the six texts diverge between
the runs (different pass sizes round differently at near-ties). The policy
needs a copy's expected value to beat the MTP drafts' by 8% (`MARGIN`), so
near break-even it stays with MTP.

Through the HTTP server the rewrite ran at 74.8 tok/s greedy and 73.2 at
temperature 0.7 with depth 4 (lookup drafts are verified like any other
draft, so sampling stays exact). `--no-lookup` turns it off; `timings` reports
`lookup_rounds`, `lookup_n`, `lookup_n_accepted`.

### A copy-pointer attention head (measured, not used)

The last attention layer's head 14 points at what is copied next: where its
largest attention weight is >= 0.5, the token at that position is the next
token 95% / 95% / 86% of the time (file rewrite / edit reply / quote +
explain), and four tokens from there are accepted 3.7 / 3.5 / 2.8 deep. It
finds sources the suffix lookup has no match for yet: 43 and 52 of 446
positions in the edit and quote turns. (The first attention layer's head 1 does
the same one step earlier: it points at the previous occurrence of the current
token.)

As a draft source it adds little on top of lookup: a round-by-round simulation
on the greedy text with the measured pass and head-step costs
(`scripts/q4_pointer_sim.py`) gives rewrite 91.7 -> 96.1 tok/s, edit 81.4 ->
83.8, quote 58.4 -> 60.1, review 60.3 -> 60.2, and -1 to -2% on two turns that
do not copy (there the confident pointer is right only 54-61% of the time).
+3-5% on copy-heavy turns for a kernel in the last layer and a third proposal
source: not built. What it would be good for is deciding when a copy starts
and ends, if lookup's misses at those points ever matter.

## Where an opencode session's time goes; kept system prompts (2026-12-07)

Two real `opencode run` tasks against the server, per request from its log
(tokens read / from cache / generated):

| task | requests | read | from cache | generated | model time |
|---|---|---|---|---|---|
| two options in two ~80-line files, README, compile check | 14 | 15.7k in 32.6 s | 189k | 2969 in 42.3 s (70 tok/s) | reading 43% |
| an endpoint across a 1000- and a 700-line file | 8 | 42.8k in 91.0 s | 229k | 1381 in 19.5 s (71 tok/s) | reading 82% |

- Follow-up requests are served from the cache as they should (16-160 new
  tokens each). What is read is the system prompt once (11.3k tokens, 21.7 s)
  and the tool results: a 2.6k-token file 5.5 s, both big files in one go
  30.7k tokens, 66.6 s. So the split depends on the files; with small ones
  generation is 80% of what follows the system prompt.
- The system prompt was read again at the start of every session. Its 11,262
  tokens in front of the first user turn are identical for sessions in one
  folder and identical up to token 7,146 (the line with the folder name)
  across folders, but they lived only in a conversation slot, which the next
  two conversations evict (opencode's title request has its own prompt).

`_Prefix` in `q4_server.py`: a system prompt of >= 2048 tokens is kept apart
from the conversations: copies of the attention caches' rows (28 KB per token),
the MTP head's, and snapshots at its end, at the starts of its messages
(opencode: 5,217, after the tools block) and where it stopped matching a prompt
kept before. A new conversation starts from a copy; the rows and snapshots of
one prefix come from one read, so a restart continues bit for bit like that
read (`scripts/q4_prefix_check.py`; against a read with other chunk boundaries
the text can differ at a near-tie, as with any change of pass sizes). Two are
kept in memory (`--prefixes`, ~0.5 GB each), four on disk
(`--prefix-files`, `~/.cache/mlx_spec/prefixes`, written between requests,
keyed to the checkpoint files, requantization and head), so they survive a
restart.

Session starts (`opencode run` with a one-word task, wall time incl. opencode):

| | before | now |
|---|---|---|
| first ever | 25 s | 26 s |
| first in another folder | 25 s | 14 s (reads 6,066 tokens: from the tools block on) |
| first in a third folder | 25 s | 9 s (4,137 tokens: from the folder line on) |
| a folder seen before, also after a server restart | 25 s | 1-3 s (19 tokens) |

What is left on the reading side is raw speed (~500 tok/s) for tool results.

### opencode settings against the same task (2026-12-07)

The two-file endpoint task again (opencode 1.19.3, one run each, prefix store
off so every session reads its whole system prompt; opencode samples, so single
runs vary):

| setup | system prompt | tokens read | reading | generated | wall |
|---|---|---|---|---|---|
| defaults | 11,377 | 47,699 | 96.8 s | 1,365 in 18.7 s | 122 s |
| + AGENTS.md "grep first, read ranges" | 11,573 | 39,365 | 77.1 s | 1,730 in 24.6 s | 105 s |
| + todowrite, task, webfetch, skill off | 5,533 | 41,188 | 79.9 s | 1,166 in 16.1 s | 98 s |
| + tools off + strict read rules | ~5,600 | 30,099 | 62.6 s | 5,122 in 70.6 s | 140 s |

- The ten tool definitions are 5,217 tokens (bash 1,331, task 867, todowrite
  659, read 477, edit 462, webfetch 329, grep 311, write 300, glob 266, skill
  165). A project or global `"tools": {"todowrite": false, ...}` removes the
  definitions, and opencode then also drops its todo / subagent guidance: the
  instruction block goes from 6,243 to 2,223 tokens.
- The soft instruction was followed in one run (one file whole, the other in
  windows) and ignored in the next. The strict one was followed (grep, then
  16 windows) and was slower: 32 requests instead of 8, and what it saved in
  reading it spent on generating tool calls. For a change that touches much of
  a file, reading the file once is close to optimal.
- `tool_output.max_lines` (documented for newer versions) does nothing here.
- Set up: an agent `local` in `~/.config/opencode/opencode.jsonc` (`"agent":
  {"local": {"mode": "primary", "model": "qwen4-local/qwen4", "tools":
  {"todowrite": false, "task": false, "webfetch": false, "skill": false}}}`),
  used with `opencode --agent local` (or Tab in the TUI). It keeps opencode's
  own prompt: 5,240 tokens against 11,281 for the default `build` agent, which
  is unchanged for other models.

### Raw reading speed: where a 512-token chunk goes (2026-12-07)

One linear layer on a 512-token chunk, each part alone (ms; rate where it is a
matmul; this GPU's bf16 GEMM at the qkv shape: 3.24 ms, 5.31 TFLOPS):

| part | ms | rate |
|---|---|---|
| in_proj_qkv 2048 -> 8192 (6-bit) | 3.57 | 4.81 TFLOPS |
| in_proj_z, out_proj (6-bit) | 1.86 + 1.89 | 4.6 TFLOPS |
| the two mixers (norm 0.39, down 0.77, up 0.70 each) | 3.62 | 2.8-3.1 (GEMM at that shape: 2.86) |
| 8 experts per token (4-bit, sorted gather) | 9.07 | 2.84 TFLOPS |
| shared expert | 0.98 | 3.29 TFLOPS |
| weighted sum of the experts + shared | 1.45 | |
| recurrence (512 steps in sequence) | 1.36 | |
| conv over time + norms + gates, gated norm, inject, router, top-8 | 0.76 + 0.84 + 0.47 + 0.56 | |
| the compiled layer as it runs | 22.8 | 3.0 TFLOPS over 68 GFLOP |

- The dense projections are at 87-90% of a plain GEMM: MLX's quantized matmul
  is not the problem (dequantizing first and using a GEMM: 3.50 ms, no gain).
- The experts are the one part well under the GEMM rate, 40% of the layer.
  MLX's `gather_qmm` reaches GEMM rates when one group has >= 32 rows of one
  expert (4.6-5.0 TFLOPS; 1.3 TFLOPS for 2-8 rows, 2.5 for 16). Regrouping the
  rows by expert in 32s (one sync per layer for the routing) was tried on real
  activations: 65-77% of the rows of a 1024-token chunk fall in full groups,
  the output is bit-identical, and it is 5-7% **slower**: with sorted, skewed
  routing the one-row-per-group path already gets 3.9 TFLOPS at 1024 tokens,
  and the gathers and the sync eat the rest. Not kept.
- What that showed instead: the experts get cheaper per token with more rows
  per expert (8.70 / 7.34 / 6.59 ms per 512 tokens in chunks of 512 / 1024 /
  2048), and the whole read is fastest at 1024: 472 / 529 / 550 / 548 tok/s
  for chunks of 256 / 512 / 1024 / 2048 on a 9k prompt, 517 -> 542 on 28k,
  for 0.8 GB more peak memory (23.5 -> 24.3 GB). The server reads in chunks of
  1024 now (`--prefill-chunk`).
- What is left is not one thing: ~6 ms per layer of elementwise glue (weighted
  sum, norms, gates, inject, recurrence) that kernels sized for prefill could
  perhaps halve, and the experts' last 20% to the GEMM rate, which needs a
  grouped quantized GEMM of its own. I would put both together at ~10% for a
  lot of kernel work; nothing found that changes the picture.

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
