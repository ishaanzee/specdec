#!/usr/bin/env python3
"""Qwen4-35B-A3B: greedy baseline vs MTP speculative decoding.

  .venv/bin/python scripts/q4_bench.py --configs greedy mtp:k=3 --prompts all
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from mlx_spec import q4_fast, qwen4  # noqa: E402
from mlx_spec.decode import greedy_generate, speculative_generate  # noqa: E402


def parse_cfg(s):
    name, *kv = s.split(":")
    return name, dict(x.split("=") for x in kv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/qwen4-unc-oq4e"))
    ap.add_argument("--tok", default=str(ROOT / "models/qwen4-tok"))
    ap.add_argument("--configs", nargs="+", default=["greedy", "mtp:k=3"])
    ap.add_argument("--prompts", default="all")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--think", default="off", choices=["off", "on"])
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--fast", action="store_true", help="hand-written Metal kernels for T <= 6 passes")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--async-chunk", type=int, default=0)
    ap.add_argument("--settle", type=float, default=0, help="seconds of warm-up decoding before measuring "
                    "(after a 22 GB load the system is still swapping other apps out)")
    ap.add_argument("--repeat", type=int, default=1, help="run the whole config list this many times; report the best")
    ap.add_argument("--dense", default="", help='requantize dense matrices in memory, e.g. "gdn=5,att=5,hc=6,shared=6" '
                    "(see qwen4.requantize; changes the model slightly)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    t = time.perf_counter()
    model, config, store, raw_mtp = qwen4.load(a.model)
    print(f"loaded in {time.perf_counter() - t:.1f}s, active mem {mx.get_active_memory() / 1e9:.1f} GB", flush=True)
    spec = qwen4.Q4Spec(model)
    head = None
    if a.dense:
        if any(c.startswith(("mtp", "lmtp")) for c in a.configs):
            head = qwen4.load_mtp_head(spec, raw_mtp)
        saved = qwen4.requantize(model, a.dense, head)
        print(f"requantized {a.dense}: {saved / 1e6:.0f} MB fewer weight bytes", flush=True)
    if a.compile:
        qwen4.compile_layers(spec)
        spec.async_chunk = a.async_chunk
    fast = None
    if a.fast or any("fast=1" in c or c.startswith("fmtp") for c in a.configs):
        q4_fast.install(spec)
        fast = spec._fast
    tok = AutoTokenizer.from_pretrained(a.tok)
    gen = json.load(open(Path(a.model) / "generation_config.json"))
    eos = gen.get("eos_token_id", [])
    eos = set(eos if isinstance(eos, list) else [eos])
    for s in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(s)
        if isinstance(i, int) and i >= 0:
            eos.add(i)

    prompts = [json.loads(l) for l in open(ROOT / "bench/prompts.jsonl")]
    if a.prompts != "all":
        keep = a.prompts.split(",")
        prompts = [p for p in prompts if p["id"] in keep]

    rows = []
    if a.settle > 0:
        from mlx_spec.drafters import NoDrafter
        spec._fast = fast
        ids = list(range(1000, 1040))
        t_end = time.perf_counter() + a.settle
        while time.perf_counter() < t_end:
            speculative_generate(spec, NoDrafter(), ids, 0, 48, set())
        print(f"settled {a.settle:.0f}s", flush=True)
    for cfg in a.configs * a.repeat:
        name, kv = parse_cfg(cfg)
        # per-config override of --fast: "ar:fast=0", "mtp:k=3:fast=1"
        spec._fast = fast if int(kv.get("fast", a.fast)) else None
        for p in prompts:
            ids = tok.apply_chat_template([{"role": "user", "content": p["prompt"]}],
                                          add_generation_prompt=True, tokenize=True,
                                          enable_thinking=(a.think == "on"))
            if hasattr(ids, "input_ids"):
                ids = ids["input_ids"]
            ids = list(ids)
            if name == "greedy":
                r = greedy_generate(model, ids, a.max_tokens, eos)
            elif name == "ar":  # one token per step through the spec path (compiled if --compile)
                from mlx_spec.drafters import NoDrafter
                r = speculative_generate(spec, NoDrafter(), ids, 0, a.max_tokens, eos)
            elif name == "fmtp":  # MTP drafts fused into the verify graph, one sync per round (kernels only)
                if head is None:
                    head = qwen4.load_mtp_head(spec, raw_mtp)
                if getattr(head, "_fast_all", None) is None:
                    head.install_fast()
                    head._fast_all = head._fast
                spec._fast, head._fast = fast, head._fast_all
                vocab = mx.arange(int(kv["vocab"]), dtype=mx.uint32) if "vocab" in kv else None
                d = qwen4.Q4FusedMTP(spec, head, vocab=vocab)
                r = qwen4.fused_generate(spec, d, ids, int(kv.get("k", 2)), a.max_tokens, eos,
                                         conf=float(kv.get("conf", 0.35)), lookup=bool(int(kv.get("lookup", 0))))
            elif name in ("mtp", "lmtp"):  # lmtp: prompt lookup + MTP (Q4LookupMTP)
                if head is None:
                    head = qwen4.load_mtp_head(spec, raw_mtp)
                    print(f"mtp head loaded (norms folded: {head.folded})", flush=True)
                vocab = None
                if "vocab" in kv:
                    vocab = mx.arange(int(kv["vocab"]), dtype=mx.uint32)
                if fast is not None and getattr(head, "_fast_all", None) is None:
                    head.install_fast()
                    head._fast_all = head._fast
                head._fast = getattr(head, "_fast_all", None) if spec._fast is not None else None
                d = qwen4.Q4MTPDrafter(spec, head, vocab=vocab, conf=float(kv.get("conf", 0)))
                if name == "lmtp":
                    d = qwen4.Q4LookupMTP(d, k_lookup=int(kv.get("k", 5)), k_mtp=int(kv.get("kmtp", 2)),
                                          n_min=int(kv.get("nmin", 3)))
                r = speculative_generate(spec, d, ids, int(kv.get("k", 5 if name == "lmtp" else 3)), a.max_tokens, eos,
                                         profile=a.profile)
            else:
                raise SystemExit(f"unknown config {name}")
            text = tok.decode(r.tokens)
            row = dict(config=cfg, prompt=p["id"], n_prompt=len(ids), n_gen=r.n_gen,
                       tok_s=round(r.gen_tok_s, 2), prefill_tok_s=round(r.prompt_tok_s, 1),
                       accept=round(r.accept_rate, 3) if r.rounds and r.draft_n else None,
                       tokens=r.tokens)
            rows.append(row)
            if a.profile and r.rounds:
                print(f"   per round: draft {r.draft_s / r.rounds * 1e3:.1f} ms  verify {r.verify_s / r.rounds * 1e3:.1f} ms  "
                      f"rollback {r.rollback_s / r.rounds * 1e3:.1f} ms  tokens/round {r.n_gen / r.rounds:.2f}")
            print(f"{cfg:24s} {p['id']:10s} gen {r.n_gen:4d}  {r.gen_tok_s:6.2f} tok/s  "
                  f"prefill {r.prompt_tok_s:7.1f} tok/s  accept {row['accept']}", flush=True)
            if a.show:
                print("   >>>", text[:600].replace("\n", "\n   "), flush=True)
        mx.clear_cache()

    # agreement with greedy
    g = {r["prompt"]: r["tokens"] for r in rows if r["config"] == "greedy"}
    for r in rows:
        if r["config"] != "greedy" and r["prompt"] in g:
            a_, b_ = g[r["prompt"]], r["tokens"]
            m = next((i for i, (x, y) in enumerate(zip(a_, b_)) if x != y), min(len(a_), len(b_)))
            r["match_greedy"] = m
    if a.repeat > 1:  # keep each (config, prompt)'s fastest run
        best = {}
        for r in rows:
            k = (r["config"], r["prompt"])
            if k not in best or r["tok_s"] > best[k]["tok_s"]:
                best[k] = r
        rows = list(best.values())
    print("\nsummary (mean tok/s per config" + (f", best of {a.repeat}" if a.repeat > 1 else "") + "):")
    for cfg in a.configs:
        rs = [r for r in rows if r["config"] == cfg]
        mean = sum(r["tok_s"] for r in rs) / len(rs)
        tot = sum(r["n_gen"] for r in rs) / sum(r["n_gen"] / r["tok_s"] for r in rs)
        mg = [r.get("match_greedy") for r in rs if "match_greedy" in r]
        print(f"  {cfg:24s} mean {mean:6.2f}  overall {tot:6.2f} tok/s"
              + (f"  greedy-match prefix {mg}" if mg else ""))
    print(f"peak mem {mx.get_peak_memory() / 1e9:.1f} GB")
    if a.out:
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
