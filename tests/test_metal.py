import numpy as np
import pytest

from tiny_accel import metal_backend as mb
from tiny_accel.backends import get_backends
from tiny_accel.reference import K_MAX, ref_matmul_int64

AVAILABLE, REASON = mb.metal_status()
needs_metal = pytest.mark.skipif(not AVAILABLE, reason=REASON)
rng = np.random.default_rng(5)


def rand_i8(*shape):
    return rng.integers(-127, 128, shape, dtype=np.int8)


@needs_metal
@pytest.mark.parametrize("M,K,N", [(1, 1, 1), (1, 768, 3072), (3, 70, 50257),
                                   (8, 129, 17), (9, 129, 17), (33, 47, 65)])
def test_metal_exact(M, K, N):
    a, w = rand_i8(M, K), rand_i8(K, N)
    assert np.array_equal(mb.metal_matmul(a, w), ref_matmul_int64(a, w))


@needs_metal
@pytest.mark.parametrize("M", [1, 17])  # gemv kernel and tiled kernel
def test_metal_exact_at_k_max(M):
    a = np.full((M, K_MAX), 127, np.int8)
    w = np.full((K_MAX, 2), -127, np.int8)
    assert np.all(mb.metal_matmul(a, w) == -127 * 127 * K_MAX)


@needs_metal
def test_prepared_metal_matches():
    a, w = rand_i8(4, 300), rand_i8(300, 70)
    b = get_backends()["metal"]
    assert np.array_equal(b.finish(b.prepare(a, w)()), ref_matmul_int64(a, w))


def test_fallback_when_unavailable(monkeypatch):
    monkeypatch.setattr(mb, "metal_status", lambda: (False, "x"))
    a, w = rand_i8(3, 40), rand_i8(40, 5)
    out, device = mb.matmul_with_fallback(a, w)
    assert device == "cpu"
    assert np.array_equal(out, ref_matmul_int64(a, w))


def test_backend_reports_reason_when_unavailable(monkeypatch):
    monkeypatch.setattr(mb, "metal_status", lambda: (False, "no MPS device"))
    b = mb.make_backend()
    assert b.available is False and b.reason == "no MPS device"


def test_auto_picks_faster_and_is_exact(monkeypatch):
    calls = []
    fast = lambda a, w: calls.append("fast") or ref_matmul_int64(a, w)
    slow = lambda a, w: (calls.append("slow"),
                         __import__("time").sleep(0.01))[1] or \
        ref_matmul_int64(a, w)
    auto = mb.AutoChooser({"slow": slow, "fast": fast})
    a, w = rand_i8(2, 10), rand_i8(10, 3)
    assert np.array_equal(auto(a, w), ref_matmul_int64(a, w))
    assert auto.choice[(2, 10, 3)] == "fast"
    calls.clear()
    auto(a, w)
    assert calls == ["fast"]  # calibrated once per shape


@pytest.mark.skipif(not mb.metal_status()[0], reason="no Metal")
def test_metal_rejects_minus_128_that_could_overflow():
    a = np.full((1, K_MAX), -128, np.int8)
    w = np.full((K_MAX, 1), -128, np.int8)
    with pytest.raises(AssertionError, match="-128"):
        mb.metal_matmul(a, w)


@needs_metal
@pytest.mark.parametrize("M,K,N", [(65, 47, 50257), (130, 1, 5), (130, 33, 70)])
def test_metal_tiled_exact_beyond_one_tile_row(M, K, N):
    """Tiled kernel (M > GEMV_MAX_M) with more than one 64-row tile, and the
    GPT-2 vocabulary width, which is not a multiple of the 64-column tile."""
    assert M > mb.GEMV_MAX_M
    a, w = rand_i8(M, K), rand_i8(K, N)
    assert np.array_equal(mb.metal_matmul(a, w), ref_matmul_int64(a, w))


def test_auto_without_metal_uses_cpu_only(monkeypatch):
    monkeypatch.setattr(mb, "metal_status", lambda: (False, "no MPS device"))
    b = mb.make_auto_backend()
    assert b.available is True
    assert list(b.matmul.options) == ["numpy-blas"]
    a, w = rand_i8(5, 40), rand_i8(40, 7)
    assert np.array_equal(b.matmul(a, w), ref_matmul_int64(a, w))
    assert b.matmul.choice[(5, 40, 7)] == "numpy-blas"


def test_metal_refuses_shapes_past_uint32_indexing():
    """The kernels index with uint; K*N >= 2**32 would wrap. Zero-stride
    views give the shape without allocating 5 GB."""
    K, N = 100_000, 50_000
    a = np.broadcast_to(np.int8(1), (1, K))
    w = np.broadcast_to(np.int8(1), (K, N))
    with pytest.raises(AssertionError, match="2\\*\\*32"):
        mb._check(a, w)
