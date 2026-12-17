"""Independent integer reference for the int8 math.

Nothing here calls golden.py. The matmuls use integer arithmetic only
(int64 numpy einsum, or torch int64), never float BLAS, so they check the
golden model's float64 shortcut and every accelerated backend from outside.

Quantize rule (the contract every backend must reproduce bit for bit):
* input is float32 (other dtypes are cast to float32 first)
* scale = max|x| / 127 per slice, as float32; 1.0 for an all-zero slice
* q = round-half-to-even(x / scale) in float32, clipped to [-127, 127]
"""

import numpy as np

QMAX = 127
# Largest K whose worst-case dot product (K * 127 * 127) fits in int32.
K_MAX = (2**31 - 1) // (QMAX * QMAX)
# int8 also holds -128, which the quantize rule never produces. Past this K,
# a -128 * -128 dot product could overflow int32, so such inputs are refused.
K_SAFE_ANY_INT8 = (2**31 - 1) // (128 * 128)


def check_no_minus_128(a: np.ndarray, b: np.ndarray) -> None:
    """Refuse -128 when K is large enough for it to overflow int32.

    Scans the inputs only past K_SAFE_ANY_INT8, so normal calls pay nothing.
    """
    if a.shape[-1] > K_SAFE_ANY_INT8:
        assert a.min() > -128 and b.min() > -128, (
            "int8 -128 with K > %d could overflow the int32 accumulator; "
            "inputs must be in [-127, 127]" % K_SAFE_ANY_INT8)


def _check(a: np.ndarray, b: np.ndarray) -> None:
    assert a.dtype == np.int8 and b.dtype == np.int8, "int8 inputs only"
    assert a.shape[-1] <= K_MAX, "int32 accumulator could overflow"
    check_no_minus_128(a, b)


def ref_matmul_int64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """int8 x int8 -> int32 using int64 einsum (broadcasts like matmul)."""
    _check(a, b)
    return int64_product(a.astype(np.int64), b.astype(np.int64)).astype(np.int32)


def int64_product(a64: np.ndarray, b64: np.ndarray) -> np.ndarray:
    """The integer product used by ref_matmul_int64, on int64 inputs."""
    if b64.ndim == 1 or a64.ndim == 1:
        out = np.matmul(a64, b64)
    else:
        batch = np.broadcast_shapes(a64.shape[:-2], b64.shape[:-2])
        a64 = np.broadcast_to(a64, batch + a64.shape[-2:])
        b64 = np.broadcast_to(b64, batch + b64.shape[-2:])
        out = np.einsum("...mk,...kn->...mn", a64, b64)
    return out


def ref_matmul_torch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Same contract as ref_matmul_int64, computed by torch int64 on CPU."""
    import torch

    _check(a, b)
    ta = torch.from_numpy(a).to(torch.int64)
    tb = torch.from_numpy(b).to(torch.int64)
    return torch.matmul(ta, tb).to(torch.int32).numpy()


def ref_quantize(x: np.ndarray, axis: int):
    """Quantize rule above, written independently of golden.quantize."""
    x = np.asarray(x, dtype=np.float32)
    amax = np.abs(x).max(axis=axis, keepdims=True)
    scale = np.ones_like(amax)
    nz = amax > 0
    scale[nz] = amax[nz] / np.float32(QMAX)
    q = np.round(x / scale)  # numpy rounds half to even
    return np.clip(q, -QMAX, QMAX).astype(np.int8), scale.astype(np.float32)
