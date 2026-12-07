#!/usr/bin/env python3
"""Fetch a fine-tuned MTP draft head for the Qwen4 checkpoint (only its tensors, ~80 MB of traffic).

    .venv/bin/python scripts/q4_fetch_head.py            # the chain-tuned head, to models/mtp-heads/

Published oQ4e checkpoints with a retrained head keep the base checkpoint's shard
layout, tensor names and quantization, so the ``mtp.*`` tensors can be read out of
the remote shards with HTTP range requests and put over ours at load
(``qwen4.load_mtp_head(..., tuned=file)``; the server and chat use the file when
it exists). The default is zjj1993/Qwen4-35B-A3B-oQ4e-mtp-ChainTuned (Apache-2.0,
https://github.com/zengjiajun0623/qwen4-mtp-chaintune): the head trained on its own
chained steps, experts unchanged, so shards 3 and 4 hold everything that differs.
"""
import argparse
import json
import struct
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="zjj1993/Qwen4-35B-A3B-oQ4e-mtp-ChainTuned")
ap.add_argument("--shards", default="3,4", help="shards of the repo that hold mtp.* tensors")
ap.add_argument("--of", type=int, default=7, help="number of shards of the checkpoint")
ap.add_argument("--out", default=str(ROOT / "models/mtp-heads/qwen4-chaintuned-v3.safetensors"))
a = ap.parse_args()


def rng(url, lo, hi):
    req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi - 1}", "User-Agent": "curl"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    assert len(data) == hi - lo, (len(data), hi - lo)
    return data


tensors, total = {}, 0
for sh in a.shards.split(","):
    url = f"https://huggingface.co/{a.repo}/resolve/main/model-{int(sh):05d}-of-{a.of:05d}.safetensors"
    n = struct.unpack("<Q", rng(url, 0, 8))[0]
    h = json.loads(rng(url, 8, 8 + n))
    m = sorted((v["data_offsets"][0], v["data_offsets"][1], k) for k, v in h.items() if k.startswith("mtp."))
    spans = []          # neighbouring tensors (gaps under 4 MB) in one request
    for lo, hi, k in m:
        if spans and lo - spans[-1][1] < 4 << 20:
            spans[-1][1] = hi
            spans[-1][2].append((lo, hi, k))
        else:
            spans.append([lo, hi, [(lo, hi, k)]])
    for lo, hi, items in spans:
        blob = rng(url, 8 + n + lo, 8 + n + hi)
        total += len(blob)
        for tlo, thi, k in items:
            tensors[k] = (h[k]["dtype"], h[k]["shape"], blob[tlo - lo: thi - lo])
    print(f"shard {sh}: {len(m)} mtp tensors in {len(spans)} requests", flush=True)

hdr, off, blobs = {}, 0, []
for k in sorted(tensors):
    dt, shape, data = tensors[k]
    hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
    off += len(data)
    blobs.append(data)
hj = json.dumps(hdr).encode()
hj += b" " * (-len(hj) % 8)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "wb") as f:
    f.write(struct.pack("<Q", len(hj)))
    f.write(hj)
    for b in blobs:
        f.write(b)
print(f"{a.out}: {len(tensors)} tensors, {off / 1e6:.1f} MB (downloaded {total / 1e6:.1f} MB)")
