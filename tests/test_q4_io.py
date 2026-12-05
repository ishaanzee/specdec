"""The C row reader and the n-gram read-ahead bookkeeping (no checkpoint needed)."""
import os
import time

import numpy as np
import pytest

from mlx_spec import q4_io, qwen4


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("rows")
    rng = np.random.default_rng(0)
    out = []
    for i in range(3):
        data = rng.integers(0, 256, 1 << 20, dtype=np.uint8)
        p = d / f"f{i}.bin"
        data.tofile(p)
        out.append((os.open(p, os.O_RDONLY), data))
    yield out
    for fd, _ in out:
        os.close(fd)


@pytest.mark.parametrize("n,width,slices", [(1, 64, 8), (7, 8, 64), (5000, 64, 64), (5000, 8, 1), (333, 256, 16)])
def test_pread_rows(files, n, width, slices):
    if q4_io.lib() is None:
        pytest.skip("no C compiler")
    rng = np.random.default_rng(n + width)
    which = rng.integers(0, len(files), n)
    offs = rng.integers(0, (1 << 20) - width, n).astype(np.int64)
    fds = np.array([files[w][0] for w in which], np.int32)
    out = np.empty((n, width // 4), np.uint32)
    assert q4_io.pread_rows(fds, offs, out, slices)
    ref = np.stack([files[w][1][o:o + width] for w, o in zip(which, offs)])
    assert np.array_equal(out.view(np.uint8).reshape(n, width), ref)


def test_pread_rows_short_read(files):
    if q4_io.lib() is None:
        pytest.skip("no C compiler")
    out = np.empty((2, 16), np.uint32)
    fds = np.array([files[0][0]] * 2, np.int32)
    assert not q4_io.pread_rows(fds, np.array([0, (1 << 20) - 8], np.int64), out, 2)   # the second runs off the file


class _Store(qwen4.NgramStore):
    """``NgramStore``'s read-ahead logic over a stand-in for the table."""

    def __init__(self):
        self.ahead, self._ahead_pool, self.reads = None, None, []

    def read(self, g):
        time.sleep(0.02)
        self.reads.append(g.tolist())
        return (g * 2,)


def test_read_ahead_is_used_once_and_only_for_its_key():
    st = _Store()
    assert st.take_ahead(b"a") is None
    st.read_ahead(b"a", np.arange(4))
    assert st.take_ahead(b"b") is None            # another pass: not its rows; the pending read is dropped
    assert st.take_ahead(b"a") is None
    st.read_ahead(b"a", np.arange(4))
    got = st.take_ahead(b"a")                     # waits for the thread
    assert np.array_equal(got[0], np.arange(4) * 2)
    assert st.take_ahead(b"a") is None            # consumed
