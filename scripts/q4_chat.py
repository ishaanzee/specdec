#!/usr/bin/env python3
"""Chat with Qwen4-35B-A3B-Uncensored (oQ4e) using MTP speculative decoding.

  .venv/bin/python scripts/q4_chat.py                 # thinking off, greedy
  .venv/bin/python scripts/q4_chat.py --think --temp 0.7
  .venv/bin/python scripts/q4_chat.py --lookup        # + prompt lookup (long code edits, summaries)
  .venv/bin/python scripts/q4_chat.py --dense ""      # the checkpoint's own 8-bit dense matrices

Decoding: hand-written Metal kernels (mlx_spec/q4_fast.py), up to 2 MTP drafts
per round, the second only when the head is confident (--conf), drafts and
accept/reject computed on the GPU inside the verify pass (one sync per round).
The dense (non-expert) matrices are requantized from 8 to 6 bits at load: 15%
fewer bytes per token, perplexity +0.01% +- 0.35% (notes/qwen4.md).

Commands: /reset clears the conversation, /quit exits.
Each turn re-prefills the whole conversation (no cross-turn cache yet).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from mlx_spec import q4_fast, qwen4  # noqa: E402
from mlx_spec.decode import speculative_generate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(ROOT / "models/qwen4-unc-oq4e"))
ap.add_argument("--k", type=int, default=2)
ap.add_argument("--conf", type=float, default=0.35, help="keep drafting while the head's cumulative top-1 prob >= this")
ap.add_argument("--lookup", action="store_true", help="prompt-lookup drafts (up to 5 tokens) when they pay off")
ap.add_argument("--no-fast", action="store_true", help="stock MLX ops instead of the hand-written kernels")
ap.add_argument("--dense", default="all=6", help='requantize dense matrices at load ("" keeps the 8-bit ones; '
                '"gdn=5,att=5,hc=6,shared=6" is faster still, perplexity +0.7%% +- 0.4%%; see notes/qwen4.md)')
ap.add_argument("--vocab", type=int, default=65536, help="rows of the draft head (7%% of tokens are past 32768)")
ap.add_argument("--max-tokens", type=int, default=2048)
ap.add_argument("--temp", type=float, default=0.0)
ap.add_argument("--think", action="store_true")
ap.add_argument("--system", default=None)
a = ap.parse_args()

print("loading...", flush=True)
model, config, store, raw = qwen4.load(a.model)
spec = qwen4.Q4Spec(model)
head = qwen4.load_mtp_head(spec, raw)
if a.dense:
    qwen4.requantize(model, a.dense, head)
qwen4.compile_layers(spec)
if not a.no_fast:
    q4_fast.install(spec)
    head.install_fast()
vocab = mx.arange(a.vocab, dtype=mx.uint32) if a.vocab else None
tok = AutoTokenizer.from_pretrained(ROOT / "models/qwen4-tok")
gen = json.load(open(Path(a.model) / "generation_config.json"))
eos = gen.get("eos_token_id", [])
eos = set(eos if isinstance(eos, list) else [eos])
eos.add(tok.convert_tokens_to_ids("<|im_end|>"))

msgs = [{"role": "system", "content": a.system}] if a.system else []
print("ready. /reset, /quit\n")
while True:
    try:
        user = input("you> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if user in ("/quit", "/exit"):
        break
    if user == "/reset":
        msgs = msgs[:1] if a.system else []
        print("(cleared)\n")
        continue
    if not user:
        continue
    msgs.append({"role": "user", "content": user})
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                  enable_thinking=a.think)
    ids = list(ids["input_ids"] if hasattr(ids, "input_ids") else ids)
    fused = None
    if a.temp == 0 and not a.no_fast:
        fused = qwen4.Q4FusedMTP(spec, head, vocab=vocab)
        if not fused.room(len(ids) + a.max_tokens):  # the head's fused attention needs the context under its budget
            fused = None
    if fused is not None:
        r = qwen4.fused_generate(spec, fused, ids, a.k, a.max_tokens, eos, conf=a.conf, lookup=a.lookup)
    else:
        # confidence gating compares greedy drafts; with sampling keep a fixed draft length
        d = qwen4.Q4MTPDrafter(spec, head, vocab=vocab, conf=a.conf if a.temp == 0 else 0.0)
        k = a.k
        if a.lookup:
            d, k = qwen4.Q4LookupMTP(d, k_mtp=a.k), 5
        r = speculative_generate(spec, d, ids, k, a.max_tokens, eos, temperature=a.temp)
    toks = [t for t in r.tokens if t not in eos]
    text = tok.decode(toks)
    print(f"\nqwen> {text}\n")
    acc = f"{r.accept_rate:.2f}" if r.accept_rate is not None else "-"
    print(f"  [{r.n_gen} tok, {r.gen_tok_s:.1f} tok/s, prefill {len(ids)} tok at {r.prompt_tok_s:.0f} tok/s,"
          f" accept {acc}]\n")
    msgs.append({"role": "assistant", "content": text})
