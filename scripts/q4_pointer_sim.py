"""Round-by-round simulation on the model's own greedy text: MTP only, MTP + suffix lookup (the server's policy),
and the same plus drafts from the copy-pointer attention head (last attention layer, head 14).
Truth is the greedy text; costs are measured pass / head-step times."""
import sys, argparse, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import numpy as np
import mlx.core as mx
from mlx_lm.models.qwen4_exp import layers as L4
from mlx_spec import q4_server as Q, server as S, lookup as LK

ROOT = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
ap = argparse.ArgumentParser(); Q.add_args(ap)
ap.add_argument("--gen", type=int, default=450)
ap.add_argument("--head", type=int, default=14)
ap.add_argument("--tau", type=float, default=0.5)
a = ap.parse_args()
a.no_warmup = True
eng = Q.build_engine(a)
spec, tok, head, d = eng.spec, eng.tokenizer, eng.head, eng.d
src = open(ROOT + "/mlx_spec/q4_io.py").read()
PROMPTS = {
    "rewrite file": f"Here is q4_io.py:\n\n```python\n{src}```\n\nRename `pread_rows` to `read_rows` everywhere and give `lib()` an optional `cc` argument for the compiler name (default \"cc\"). Output the complete updated file in one code block, nothing else.",
    "edit tool": f"Here is q4_io.py:\n\n```python\n{src}```\n\nMake `pread_rows` raise ValueError when `slices` is below 1. Reply with only a JSON object with the keys \"old_string\" (the exact existing lines of the whole function) and \"new_string\" (the whole function after the change).",
    "quote + explain": f"Here is q4_io.py:\n\n```python\n{src}```\n\nWalk through the function `lib()` statement by statement: quote each statement in a code block, then explain it in one sentence.",
    "review": f"Here is q4_io.py:\n\n```python\n{src}```\n\nReview this code: list the three most likely bugs or edge cases, each with the relevant lines quoted.",
    "questions about code": f"Here is q4_io.py:\n\n```python\n{src}```\n\nWhat does `pread_rows` return when the helper cannot be compiled, and which callers have to handle that? Answer in a short paragraph and name the relevant identifiers.",
    "explain (no copy)": "Explain how a B-tree index speeds up database queries, and when it does not help.",
}
PASS_MS = [0, 24.0, 29.5, 35.0, 40.1, 48.5]     # 1-5 rows, quiet GPU (24.0 x the measured ratios)
HEAD_MS, FIXED_MS = 4.0, 1.5
rec = []
orig = L4.scaled_dot_product_attention


def hook(q, k, v, cache=None, scale=1.0, mask=None):
    _, H, Sq, _ = q.shape
    n = k.shape[2]
    h = a.head
    sc = (q[0, h].astype(mx.float32) @ k[0, h // (H // k.shape[1])].astype(mx.float32).T) * scale     # [S, n]
    sc = mx.where(mx.arange(n)[None, :] <= mx.arange(n - Sq, n)[:, None], sc, -mx.inf)
    p = mx.softmax(sc, axis=-1)
    am, pm = mx.argmax(p, axis=-1), mx.max(p, axis=-1)
    mx.eval(am, pm)
    rec.append((np.array(am), np.array(pm)))
    return orig(q, k, v, cache=cache, scale=scale, mask=mask)


def simulate(seq, start, d1, p1, d2, p2, ptr, pw, mode):
    """mode: 'mtp', 'lookup', 'pointer'. Returns (ms, tokens, rounds, stats)."""
    n = len(seq)
    lk, pol = LK.SuffixLookup(), LK.LookupPolicy()
    L = start + 1                      # seq[L] is `last`
    lk.start(seq[: L + 1].tolist())
    ms, rounds, st = 0.0, 0, dict(lookup=0, pointer=0, mtp=0, ptr_sent=0, ptr_acc=0)
    qp = [0.9] * 4                     # acceptance of pointer drafts by depth
    while L < n - 6:
        heads = 0
        drafts, kind = None, None
        cont, mlen, s = lk.find(4) if mode != "mtp" else ([], 0, -1)
        # pointer proposal: the previous pass's query (position L - 1) pointed at a token equal to `last`
        pc = []
        if mode == "pointer":
            ai = int(ptr[L - 1])
            if pw[L - 1] >= a.tau and ai < L and seq[ai] == seq[L]:
                pc = seq[ai + 1: min(ai + 5, L + 1)].tolist()
        if cont and pol.kind(mlen, s) == "streak":
            j = pol.depth(len(cont), "streak")
            if j:
                drafts, kind = cont[:j], "lookup"
        if drafts is None and pc and (not cont or pc[: len(cont)] != cont[: len(pc)] or len(pc) >= len(cont)):
            # the pointer needs no head step: send while its tracked acceptance pays
            e, p, best_j, best_v = 1.0, 1.0, 0, (1 + 0.9 + 0.9 * pol.a2) / (LK.PASS[3] + 2 * LK.HEAD)
            for j in range(1, len(pc) + 1):
                p *= qp[j - 1]; e += p
                if e / LK.PASS[j + 1] > best_v:
                    best_j, best_v = j, e / LK.PASS[j + 1]
            if best_j >= 2:
                drafts, kind = pc[:best_j], "pointer"
        if drafts is None:
            heads = 1
            if cont and cont[0] == d1[L]:
                j = pol.depth(len(cont), pol.kind(mlen, s), float(p1[L]))
                if j:
                    drafts, kind = cont[:j], "lookup"
            if drafts is None:
                heads = 2
                drafts, kind = ([int(d1[L]), int(d2[L])] if p1[L] * p2[L] >= 0.35 else [int(d1[L])]), "mtp"
        truth = seq[L + 1: L + 1 + len(drafts)].tolist()
        na = 0
        while na < len(drafts) and drafts[na] == truth[na]:
            na += 1
        new = seq[L + 1: L + 2 + na].tolist()
        if mode != "mtp":
            pol.update(cont, mlen, s, new, kind == "lookup", len(drafts), na)
            lk.extend(new)
        if pc:      # score the pointer proposal against what was emitted, sent or not
            for i in range(min(len(pc), len(new))):
                hit = pc[i] == new[i]
                qp[i] = 0.8 * qp[i] + 0.2 * hit
                if not hit:
                    break
        if kind == "pointer":
            st["ptr_sent"] += len(drafts); st["ptr_acc"] += na
        st[kind] += 1
        ms += PASS_MS[len(drafts) + 1] + HEAD_MS * heads + FIXED_MS
        rounds += 1
        L += na + 1
    return ms, L - (start + 1), rounds, st


P0 = S.GenParams(max_tokens=a.gen, sampling=S.SamplingParams(temperature=0.0))
for name, prompt in PROMPTS.items():
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True, enable_thinking=False)
    ids = ids["input_ids"] if isinstance(ids, dict) else list(ids)
    eng.reset(); eng.lookup = False
    r = eng.generate(ids, P0)
    eng.reset()
    seq = np.array(ids + r.tokens)
    n, start = len(seq), len(ids) - 1
    assert n <= 2040, n
    rec.clear()
    L4.scaled_dot_product_attention = hook
    cache = spec.make_cache()
    hid = []
    nch = -(-n // 256)
    for s0 in range(0, n, 256):
        out = spec.forward(mx.array(seq[s0:s0 + 256].tolist(), mx.uint32), cache)
        mx.eval(out.logits, out.hidden, [c.state for c in cache])
        spec.commit(cache, min(256, n - s0))
        hid.append(out.hidden)
    L4.scaled_dot_product_attention = orig
    na_ = len(rec) // nch
    ptr = np.concatenate([rec[c * na_ + na_ - 1][0] for c in range(nch)])       # the last attention layer
    pw = np.concatenate([rec[c * na_ + na_ - 1][1] for c in range(nch)])
    H = mx.concatenate(hid)
    # the head's drafts for every `last` position L: d1[L] predicts seq[L + 1], d2[L] the token after its own d1
    hc = d.make_cache()
    head(eng.embed(mx.array(seq[1:start + 1].tolist(), mx.int32)[None]), H[None, :start], hc)
    mx.eval(hc.state)
    d1, p1, d2, p2 = (np.zeros(n, t) for t in (np.int64, np.float32, np.int64, np.float32))
    for i in range(start, n - 2):
        g, multi = head(eng.embed(mx.array([int(seq[i + 1])], mx.int32)[None]), H[i][None, None], hc)
        lg = d._logits(g[:, -1:])[0].astype(mx.float32)
        t1 = d._argmax(lg); q1 = mx.exp(mx.max(lg, axis=-1) - mx.logsumexp(lg, axis=-1))
        g2, _ = head(eng.embed(t1[None].astype(mx.int32)), multi[:, -1:], hc)
        lg2 = d._logits(g2)[0].astype(mx.float32)
        t2 = d._argmax(lg2); q2 = mx.exp(mx.max(lg2, axis=-1) - mx.logsumexp(lg2, axis=-1))
        mx.eval(t1, q1, t2, q2, hc.state)
        hc.trim(1)
        d1[i + 1], p1[i + 1], d2[i + 1], p2[i + 1] = t1.item(), q1.item(), t2.item(), q2.item()
    out = {}
    for mode in ("mtp", "lookup", "pointer"):
        ms, toks, rounds, st = simulate(seq, start, d1, p1, d2, p2, ptr, pw, mode)
        out[mode] = (toks / ms * 1e3, toks / rounds, st)
    base = out["mtp"][0]
    # pointer quality in real-flow terms
    Ls = np.arange(start + 1, n - 6)
    ok = (pw[Ls - 1] >= a.tau) & (ptr[Ls - 1] < Ls) & (seq[np.minimum(ptr[Ls - 1], n - 1)] == seq[Ls])
    nxt_ok = seq[np.minimum(ptr[Ls - 1] + 1, n - 1)] == seq[Ls + 1]
    print(f"[{name}] {len(r.tokens)} tokens (actual run without lookup: {len(r.tokens) / r.gen_s:.1f} tok/s, {len(r.tokens) / r.rounds:.2f} tokens/round)\n"
          f"   pointer usable (weight >= {a.tau}, points at the last token) at {ok.mean():.2f} of positions; the token after it is the next token {nxt_ok[ok].mean() if ok.any() else 0:.2f} of those times\n"
          + "\n".join(f"   {m:8s}: {out[m][0]:5.1f} tok/s simulated ({out[m][0] / base - 1:+.0%} vs MTP), {out[m][1]:.2f} tokens/round, rounds by kind {out[m][2]}" for m in out), flush=True)
