#!/usr/bin/env python3
"""Kept system prompts (q4_server ``_Prefix``), real model: what gets read, and that the output does not change.

    scripts/gpu.py .venv/bin/python scripts/q4_prefix_check.py

Three "sessions" share a long system prompt up to a line in its middle (like opencode sessions in different
folders). With one conversation slot, so that only the prefix store can help, and a store on disk in a
temporary directory. A prompt that restarts from a kept state must continue exactly like the read that passed
through that state (same chunk boundaries, so the same arithmetic): 48 greedy tokens are compared. Against a
read without any cache the text may differ at a near-tie, as any change of pass sizes does; that is reported.
"""
import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import mlx.core as mx  # noqa: E402

from mlx_spec import q4_server as Q  # noqa: E402
from mlx_spec import server as S  # noqa: E402

ap = argparse.ArgumentParser()
Q.add_args(ap)
a = ap.parse_args()
a.no_warmup, a.slots, a.prefix_files = True, 1, 0
eng = Q.build_engine(a)
# The lookup policy learns across requests, so the same prompt can be drafted differently the second
# time, and other pass sizes round differently: off, to compare the states and nothing else.
eng.lookup = False
tok = eng.tokenizer
text = (ROOT / "notes" / "qwen4.md").read_text()
half = len(text) // 4


def prompt(folder: str, user: str):
    system = f"Project notes.\n\n{text[:half]}\n\nWorking directory: /home/dev/{folder}\n\n{text[half:2 * half]}"
    ids = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                  add_generation_prompt=True, tokenize=True, enable_thinking=False)
    return ids["input_ids"] if isinstance(ids, dict) else list(ids)


A, B, C = (prompt(f, "In one sentence, what is this project about?") for f in ("alpha", "beta", "gamma"))
other = prompt("alpha", "x")[-12:]            # an unrelated tiny conversation (takes the only slot)
split = next(i for i, (x, y) in enumerate(zip(A, B)) if x != y)
gen = lambda cache: S.GenParams(max_tokens=48, sampling=S.SamplingParams(temperature=0.0), cache_prompt=cache)
print(f"system prompt {len(A) - 20} tokens; the folders differ from token {split}")


def fresh(store=None):
    eng.reset()
    eng.prefixes.clear()
    eng.prefix_dir, eng.disk = None, {}
    if store:
        eng.prefix_store(store, "check", max_files=4)


def run(name, p, at_most, ref=None):
    r = eng.generate(p, gen(True))
    read = r.n_prompt - r.n_cached
    same = "" if ref is None else f"; continues like the first read: {r.tokens == ref}"
    print(f"  {name}: read {read} of {len(p)} tokens in {r.prompt_s:.2f} s{same}", flush=True)
    assert read <= at_most, (name, read, at_most)
    assert ref is None or r.tokens == ref, name
    eng.generate(other, gen(True))             # the next conversation evicts this one from the only slot
    return r.tokens


cold = {}
for name, p in (("A", A), ("B", B), ("C", C)):
    fresh()
    cold[name] = eng.generate(p, gen(False)).tokens
# C read from the start with a stop where it leaves A: what a restart at that point has to reproduce
fresh()
run("A", A, len(A))
c_first = run("C (reference)", C, len(C))

with tempfile.TemporaryDirectory() as tmp:
    fresh(tmp)
    print("first pass:")
    a_first = run("A", A, len(A))                     # nothing kept yet
    b_first = run("B", B, len(B))                     # leaves A's prompt in the middle: read whole, with a stop there
    run("A", A, 64, a_first)                          # A's own system prompt
    run("C", C, len(C) - split + 64, c_first)         # restarts at B's stop
    run("B", B, 64, b_first)
    for _ in range(8):                                # what the server does between requests: unsaved prefixes go to disk
        eng.idle()
    files = sorted(Path(tmp).glob("*.safetensors"))
    print(f"saved: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB")
    assert len(files) == 3
    fresh(tmp)                                        # as after a restart
    print("after a restart:")
    run("C", C, 64, c_first)
    run("A", A, 64, a_first)
    run("B", B, 64, b_first)
    eng.prefix_store(tmp, "another model", max_files=4)
    assert not eng.disk                               # states of other weights are not offered
agree = lambda x, y: next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
print("tokens in common with a read without any cache (of 48): "
      + ", ".join(f"{n} {agree(t, cold[n])}" for n, t in (("A", a_first), ("B", b_first), ("C", c_first))))
print(f"ok; active memory {mx.get_active_memory() / 1e9:.1f} GB")
