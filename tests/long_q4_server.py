#!/usr/bin/env python3
"""Long prompts against a running Qwen4 server (scripts/q4_serve.sh), real model.

    .venv/bin/python tests/long_q4_server.py [--url http://127.0.0.1:8082] [--sizes 6000,20000,60000]

For each size: a document of about that many tokens (this repo's sources) with
one made-up fact near its start, and a question that needs the fact. Checks the
answer (attention has to reach back through the whole document), that reading
speed does not fall with length, and that a follow-up turn comes from the cache.
"""
import argparse
import glob
import json
import os
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8082")
ap.add_argument("--sizes", default="6000,20000,60000")
ap.add_argument("--wait", type=float, default=0, help="seconds to wait for the server to finish loading")
ap.add_argument("--min-rate", type=float, default=0.75, help="lowest allowed reading speed relative to the first size")
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def post(path, body):
    req = urllib.request.Request(a.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


t0 = time.time()
while True:
    try:
        if json.load(urllib.request.urlopen(a.url + "/health", timeout=5))["status"] == "ok":
            break
    except Exception:
        pass
    if time.time() - t0 > a.wait:
        raise SystemExit("server not ready")
    time.sleep(2)

text = "".join(open(f).read() for f in sorted(glob.glob(ROOT + "/mlx_spec/*.py")) + sorted(glob.glob(ROOT + "/notes/*.md")))
n_ctx = post("/api/show", {"model": "qwen4"})["model_info"]["qwen4.context_length"]
CHARS_PER_TOKEN = 2.9   # these files; only used to cut the document
rates = []
for i, size in enumerate(int(x) for x in a.sizes.split(",")):
    assert size < n_ctx - 300, f"{size} tokens do not fit the server's context ({n_ctx})"
    code = 4000 + 733 * (i + 1)
    # a different slice of the sources per size, so no size reads its document from the previous one's cache
    lo = (i * 150000) % max(1, len(text) - int(size * CHARS_PER_TOKEN))
    doc = text[lo: lo + int(size * CHARS_PER_TOKEN)]
    doc = doc[:1500] + f"\n\nNOTE FOR THE REVIEWER: the release code for this build is {code}.\n\n" + doc[1500:]
    m = [{"role": "user", "content": "Here are some project files.\n\n" + doc +
          "\n\nWhat is the release code for this build? Answer with the number only."}]
    r = post("/v1/chat/completions", {"model": "qwen4", "messages": m, "max_tokens": 16})
    t, ans = r["timings"], r["choices"][0]["message"]["content"]
    n = t["prompt_n"] + t["cache_n"]
    assert str(code) in ans, (size, code, ans)
    assert t["cache_n"] < 64, ("the document should not come from the cache", t)
    rates.append(t["prompt_per_second"])
    m += [{"role": "assistant", "content": ans},
          {"role": "user", "content": "In two sentences, what do these files have to do with each other?"}]
    r2 = post("/v1/chat/completions", {"model": "qwen4", "messages": m, "max_tokens": 120})
    t2 = r2["timings"]
    assert t2["cache_n"] >= n - 8, ("the follow-up should reuse the document", t2)
    print(f"{n:6d} prompt tokens: read in {t['prompt_ms'] / 1e3:6.1f} s ({t['prompt_per_second']:.0f} tok/s), answer {ans.strip()!r};"
          f" follow-up: {t2['prompt_n']} new tokens in {t2['prompt_ms'] / 1e3:.2f} s, {t2['predicted_n']} tokens at"
          f" {t2['predicted_per_second']:.0f} tok/s", flush=True)
assert min(rates) >= a.min_rate * rates[0], ("reading slows down with length", rates)
print("ok")
