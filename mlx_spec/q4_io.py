"""Scattered small file reads without the GIL.

A Qwen4 prefill chunk of 512 tokens needs 8192 rows of the n-gram table from the
SSD, each in three places (weight, scales, biases): 24576 reads of 32-128 bytes.
From Python threads that is ~0.17 s of mostly interpreter time, and the threads
hold the GIL against the thread that builds the graph. ``pread_rows`` runs the
reads in C on a GCD queue; the helper is compiled once with the system ``cc``
into ``~/.cache/mlx_spec`` (``lib()`` returns None when that fails and callers
keep their Python path).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_SRC = r"""
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <unistd.h>

typedef struct {
    int64_t n, slices, len;
    const int32_t *fds;
    const int64_t *offs;
    uint8_t *dst;
    int64_t failed;
} job_t;

static void work(void *ctx, size_t s) {
    job_t *j = (job_t *)ctx;
    int64_t lo = j->n * (int64_t)s / j->slices, hi = j->n * (int64_t)(s + 1) / j->slices;
    int64_t bad = 0;
    for (int64_t i = lo; i < hi; i++)
        if (pread(j->fds[i], j->dst + i * j->len, (size_t)j->len, (off_t)j->offs[i]) != (ssize_t)j->len) bad++;
    if (bad) __sync_fetch_and_add(&j->failed, bad);
}

/* dst[i * len : (i + 1) * len] = len bytes of fds[i] at offs[i]; returns the number of failed reads. */
int64_t q4_pread_rows(int64_t n, const int32_t *fds, const int64_t *offs, int64_t len, uint8_t *dst, int64_t slices) {
    if (slices < 1) slices = 1;
    if (slices > n) slices = n > 0 ? n : 1;
    job_t j = {n, slices, len, fds, offs, dst, 0};
    dispatch_apply_f((size_t)slices, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, work);
    return j.failed;
}
"""

_lib = False  # False: not tried; None: unavailable


def lib():
    global _lib
    if _lib is not False:
        return _lib
    _lib = None
    try:
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mlx_spec"
        cache.mkdir(parents=True, exist_ok=True)
        so = cache / f"q4io-{hashlib.sha256(_SRC.encode()).hexdigest()[:12]}.dylib"
        if not so.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                src, out = Path(tmp) / "q4io.c", Path(tmp) / "q4io.dylib"
                src.write_text(_SRC)
                subprocess.run(["cc", "-O2", "-shared", "-o", str(out), str(src)], check=True,
                               capture_output=True, timeout=120)
                os.replace(out, so)  # atomic: two processes may build at once
        L = ctypes.CDLL(str(so))
        L.q4_pread_rows.restype = ctypes.c_int64
        L.q4_pread_rows.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                    ctypes.c_void_p, ctypes.c_int64]
        _lib = L
    except Exception:
        _lib = None
    return _lib


def pread_rows(fds: np.ndarray, offs: np.ndarray, out: np.ndarray, slices: int = 32) -> bool:
    """``out[i]`` (a C-contiguous [n, ...] array) = the bytes of file ``fds[i]`` at
    ``offs[i]``. False when the helper is unavailable or a read came up short."""
    L = lib()
    if L is None:
        return False
    n = out.shape[0]
    fds = np.ascontiguousarray(fds, np.int32)
    offs = np.ascontiguousarray(offs, np.int64)
    assert out.flags.c_contiguous and fds.size == n and offs.size == n
    bad = L.q4_pread_rows(n, fds.ctypes.data, offs.ctypes.data, out.nbytes // max(n, 1), out.ctypes.data, slices)
    return bad == 0
