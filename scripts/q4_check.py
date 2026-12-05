#!/usr/bin/env python3
"""Sanity checks on the real Qwen4 checkpoint:

1. n-gram store rows == mlx-lm's own table lookup (one head, loaded lazily);
2. rollback: forward(prompt + 5 tokens) then commit(keep) gives the same next
   logits as forward(prompt + keep tokens) from scratch;
3. a short greedy generation reads like sensible text.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from mlx_spec import qwen4  # noqa: E402

model_dir = ROOT / "models/qwen4-unc-oq4e"
model, config, store, raw_mtp = qwen4.load(model_dir)
print(f"active {mx.get_active_memory() / 1e9:.1f} GB", flush=True)
spec = qwen4.Q4Spec(model)
# training mode would turn the attention layers' sparse prefill kernel off (cost then grows with the context)
assert not model.training and not model.model.layers[spec.fa_idx].self_attn.training
tok = AutoTokenizer.from_pretrained(ROOT / "models/qwen4-tok")

# 1. store vs direct dequant of one shard
import json  # noqa: E402
idx = json.load(open(model_dir / "model.safetensors.index.json"))["weight_map"]
key = next(k for k in idx if k.endswith("ngram_embedding.shards.3.weight"))
pre = key[: -len("weight")]
f = mx.load(str(model_dir / idx[key]))
w, s, b = f[pre + "weight"], f[pre + "scales"], f[pre + "biases"]
ws_key = next(k for k in idx if k.endswith("ngram_embedding.weight_scale"))
ws = mx.load(str(model_dir / idx[ws_key]))[ws_key]
rows = np.array([0, 5, 12345, w.shape[0] - 1])
gs = 128 // s.shape[1]
ref = mx.dequantize(w[mx.array(rows)], (s * ws)[mx.array(rows)], (b * ws)[mx.array(rows)], group_size=gs, bits=4)
got = store.lookup(store.starts[3] + rows)
print("1. store max|diff|", float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32)))),
      "ref scale", float(mx.max(mx.abs(ref))), "weight_scale", store.weight_scale, flush=True)

# 2. rollback
ids = tok.apply_chat_template([{"role": "user", "content": "Write a haiku about the sea."}],
                              add_generation_prompt=True, tokenize=True, enable_thinking=False)
ids = list(ids["input_ids"] if hasattr(ids, "input_ids") else ids)
extra = [tok.encode(" The")[0], 1000, 2000, 3000, 4000]
for keep in (1, 3, 5):
    c1 = spec.make_cache()
    spec.prefill(mx.array(ids), c1)
    out = spec.forward(mx.array(extra), c1)
    mx.eval(out.logits)
    spec.commit(c1, keep)
    nxt1 = spec.forward(mx.array([7]), c1).logits[-1]
    c2 = spec.make_cache()
    spec.prefill(mx.array(ids + extra[:keep]), c2)
    nxt2 = spec.forward(mx.array([7]), c2).logits[-1]
    d = float(mx.max(mx.abs(nxt1.astype(mx.float32) - nxt2.astype(mx.float32))))
    print(f"2. rollback keep={keep}: max|dlogit| {d:.4f}, argmax {int(mx.argmax(nxt1))} vs {int(mx.argmax(nxt2))}", flush=True)

# 3. generation
from mlx_spec.decode import greedy_generate  # noqa: E402
r = greedy_generate(model, ids, 60, {tok.convert_tokens_to_ids("<|im_end|>")})
print("3.", repr(tok.decode(r.tokens)), f"{r.gen_tok_s:.1f} tok/s", flush=True)
print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB")
