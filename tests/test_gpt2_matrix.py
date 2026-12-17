"""GPT-2 layer-0 matrix: safetensors parsing over byte-range fetches.

Offline tests build a small safetensors file in memory. The network test
needs TINY_ACCEL_NETWORK=1 and fetches from Hugging Face.
"""

import json
import os
import struct

import numpy as np
import pytest

from tiny_accel.gpt2_matrix import (FetchError, http_fetcher, load_layer0_fc,
                                    read_header, read_tensor)


def _safetensors_bytes(tensors: dict[str, np.ndarray]) -> bytes:
    header, blobs, pos = {}, [], 0
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [pos, pos + len(raw)]}
        blobs.append(raw)
        pos += len(raw)
    header["__metadata__"] = {"format": "pt"}
    hj = json.dumps(header).encode()
    return struct.pack("<Q", len(hj)) + hj + b"".join(blobs)


def _byte_fetcher(data: bytes, log: list | None = None):
    def fetch(start: int, end: int) -> bytes:  # inclusive end, like HTTP Range
        if log is not None:
            log.append((start, end))
        return data[start:end + 1]
    return fetch


def _tensors():
    rng = np.random.default_rng(0)
    return {"a": rng.standard_normal((5, 3)).astype(np.float32),
            "b.weight": rng.standard_normal((7,)).astype(np.float32)}


def test_parse_synthetic_safetensors():
    t = _tensors()
    fetch = _byte_fetcher(_safetensors_bytes(t))
    header, offset = read_header(fetch)
    assert set(header) >= {"a", "b.weight"}
    for name, arr in t.items():
        got = read_tensor(fetch, header, offset, name)
        assert got.dtype == np.float32
        np.testing.assert_array_equal(got, arr)


def test_row_subset_fetch():
    t = _tensors()
    data = _safetensors_bytes(t)
    header, offset = read_header(_byte_fetcher(data))
    log = []
    got = read_tensor(_byte_fetcher(data, log), header, offset, "a", rows=[4, 1])
    np.testing.assert_array_equal(got, t["a"][[4, 1]])
    row_bytes = 3 * 4
    assert sum(e - s + 1 for s, e in log) == 2 * row_bytes  # only those rows


def test_fetch_error_is_clear(monkeypatch):
    import urllib.request

    def boom(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    url = "https://example.invalid/model.safetensors"
    with pytest.raises(FetchError) as e:
        http_fetcher(url)(0, 7)
    msg = str(e.value)
    assert url in msg and "\n" not in msg


@pytest.mark.network
@pytest.mark.skipif(not os.environ.get("TINY_ACCEL_NETWORK"),
                    reason="set TINY_ACCEL_NETWORK=1 to fetch from Hugging Face")
def test_real_layer0_shapes(tmp_path):
    d = load_layer0_fc(cache_dir=tmp_path)
    assert d["W"].shape == (768, 3072) and d["W"].dtype == np.float32
    assert d["b"].shape == (3072,)
    assert d["x"].shape == (16, 768)
    assert len(d["TOKEN_IDS"]) == 16
    assert np.isfinite(d["x"]).all()
    # ln_1 output: each row has mean ~ ln bias mean, not raw embeddings
    again = load_layer0_fc(cache_dir=tmp_path, fetch=lambda s, e: 1 / 0)
    np.testing.assert_array_equal(again["W"], d["W"])  # served from cache


def _tiny_gpt2_bytes():
    """Same tensor names as GPT-2, tiny widths; wte tall enough for TOKEN_IDS."""
    from tiny_accel.gpt2_matrix import TOKEN_IDS

    rng = np.random.default_rng(2)
    f = lambda *s: rng.standard_normal(s).astype(np.float32)
    return _safetensors_bytes({
        "wte.weight": f(max(TOKEN_IDS) + 1, 4), "wpe.weight": f(16, 4),
        "h.0.ln_1.weight": f(4), "h.0.ln_1.bias": f(4),
        "h.0.mlp.c_fc.weight": f(4, 6), "h.0.mlp.c_fc.bias": f(6)})


def test_corrupt_cache_is_refetched(tmp_path):
    from tiny_accel import gpt2_matrix

    gpt2_matrix.cache_path(tmp_path).write_bytes(b"not a zip file")
    d = load_layer0_fc(tmp_path, fetch=_byte_fetcher(_tiny_gpt2_bytes()))
    assert d["W"].shape == (4, 6) and d["x"].shape == (16, 4)
    again = load_layer0_fc(tmp_path, fetch=lambda s, e: 1 / 0)  # cache now valid
    np.testing.assert_array_equal(again["W"], d["W"])
    assert not list(tmp_path.glob("*.tmp*"))  # no temp files left behind


class _FullBody:
    """A server that ignores Range: status 200, records how much is read."""

    status = 200

    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        self.log.append(n)
        return b"x" * (10**6 if n is None or n < 0 else n)


def test_ignored_range_is_rejected_without_reading_body(monkeypatch):
    import urllib.request

    log = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _FullBody(log))
    with pytest.raises(FetchError, match="ignored the byte range"):
        http_fetcher("https://example.invalid/m.safetensors")(100, 107)
    assert all(n is not None and 0 <= n <= 9 for n in log)  # never the whole body
