"""Independent integer reference vs the golden int8 math."""

import numpy as np
import pytest

from tiny_accel import golden
from tiny_accel.reference import (K_MAX, ref_matmul_int64, ref_matmul_torch,
                                  ref_quantize)

rng = np.random.default_rng(1)


def rand_i8(*shape):
    return rng.integers(-127, 128, shape, dtype=np.int8)


@pytest.mark.parametrize("a_shape,b_shape", [
    ((1, 1), (1, 1)),
    ((3, 7), (7, 50257)),
    ((4, 2, 5, 9), (4, 2, 9, 3)),
    ((2, 1, 6, 4), (3, 4, 2)),  # broadcast batch dims
])
def test_golden_matches_int64_reference(a_shape, b_shape):
    a, b = rand_i8(*a_shape), rand_i8(*b_shape)
    ref = ref_matmul_int64(a, b)
    out = golden.int8_matmul(a, b)
    assert ref.dtype == np.int32 and out.dtype == np.int32
    assert ref.shape == np.matmul(a.astype(np.int64), b.astype(np.int64)).shape
    assert np.array_equal(out, ref)


def test_k_max_is_int32_bound():
    assert K_MAX * 127 * 127 < 2**31
    assert (K_MAX + 1) * 127 * 127 >= 2**31


def test_edge_values_exact():
    a = np.full((1, K_MAX), 127, np.int8)
    b = np.full((K_MAX, 1), -127, np.int8)
    want = -127 * 127 * K_MAX
    assert ref_matmul_int64(a, b)[0, 0] == want
    assert golden.int8_matmul(a, b)[0, 0] == want


def test_overflow_guard_trips_above_k_max():
    a = np.ones((1, K_MAX + 1), np.int8)
    b = np.ones((K_MAX + 1, 1), np.int8)
    with pytest.raises(AssertionError):
        golden.int8_matmul(a, b)
    with pytest.raises(AssertionError):
        ref_matmul_int64(a, b)


def test_torch_reference_agrees():
    a, b = rand_i8(4, 2, 5, 9), rand_i8(4, 2, 9, 3)
    assert np.array_equal(ref_matmul_torch(a, b), ref_matmul_int64(a, b))


def test_quantize_matches_reference_float32():
    x = rng.standard_normal((8, 300)).astype(np.float32) * 3
    for axis in (-1, 0):
        q, s = golden.quantize(x, axis)
        rq, rs = ref_quantize(x, axis)
        assert q.dtype == np.int8 and s.dtype == np.float32
        assert np.array_equal(q, rq) and np.array_equal(s, rs)


def test_quantize_dtype_independent():
    # Values chosen so float64 division lands differently from float32.
    x64 = rng.standard_normal((64, 257)) * 7.3
    q64, s64 = golden.quantize(x64, -1)
    q32, s32 = golden.quantize(x64.astype(np.float32), -1)
    assert np.array_equal(q64, q32) and np.array_equal(s64, s32)


def test_quantize_half_to_even():
    x = np.array([[0.5, 1.5, 2.5, 127.0]], np.float32)
    q, s = golden.quantize(x, -1)
    assert s[0, 0] == 1.0
    assert q.tolist() == [[0, 2, 2, 127]]


def test_quantize_zero_row():
    q, s = golden.quantize(np.zeros((2, 5), np.float32), -1)
    assert np.all(s == 1.0) and np.all(q == 0)


def _minus128_at_k_max():
    a = np.full((1, K_MAX), -128, np.int8)
    b = np.full((K_MAX, 1), -128, np.int8)
    return a, b


def test_minus_128_that_could_overflow_is_rejected():
    a, b = _minus128_at_k_max()
    with pytest.raises(AssertionError, match="-128"):
        ref_matmul_int64(a, b)


def test_minus_128_rejected_by_numpy_blas():
    from tiny_accel import golden

    a, b = _minus128_at_k_max()
    with pytest.raises(AssertionError, match="-128"):
        golden.int8_matmul(a, b)


def test_minus_128_small_k_still_exact():
    a = np.full((2, 64), -128, np.int8)
    b = np.full((64, 3), -128, np.int8)
    assert np.all(ref_matmul_int64(a, b) == 128 * 128 * 64)
