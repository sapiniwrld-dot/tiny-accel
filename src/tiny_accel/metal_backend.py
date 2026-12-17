"""Exact int8 x int8 -> int32 matmul on the Apple GPU, with a CPU fallback.

Framework choice (checked on an M2, macOS 27.2, torch 2.15): custom Metal
kernels compiled through `torch.mps.compile_shader`. This gives integer
multiply-adds into int32 accumulators, so results are bit-exact. No
dependency beyond torch is needed. Core ML and MLX were not used here: Core ML
computes in fp16, and MLX's quantized matmul keeps activations in float, so
neither can match an int32-accumulating chip bit for bit.

Two kernels:
* `mm_gemv`  - for small M (decode): 4 output columns per thread and K
               split 8 ways inside a threadgroup, then summed.
* `mm_tiled` - for larger M: 64x64 output tiles, 4x4 outputs per thread,
               operands staged through threadgroup memory.

When Metal is unavailable (no MPS device, older torch, not a Mac), the
backend reports why, and `matmul_with_fallback` uses the CPU path
(golden.int8_matmul, also exact).

`AutoChooser` times each candidate once per (M, K, N) and then always uses
the faster one. The GPU does not win every shape: small decode matmuls are
dominated by upload/launch/download cost.
"""

import time
from typing import Callable

import numpy as np

from . import golden
from .backends import Backend, register
from .reference import K_MAX, check_no_minus_128

GEMV_MAX_M = 8
TILE = 16

SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

// Threadgroup (32, 8): x = 32 groups of 4 output columns, y = 8 slices of
// K. Each thread sums its K slice for its 4 columns and all M (<= 8) rows,
// then slice 0 adds the 8 partial sums from threadgroup memory (32 KiB).
kernel void mm_gemv(device const char* A [[buffer(0)]],
                    device const char* W [[buffer(1)]],
                    device int* C [[buffer(2)]],
                    constant uint& M [[buffer(3)]],
                    constant uint& K [[buffer(4)]],
                    constant uint& N [[buffer(5)]],
                    uint2 gid [[thread_position_in_grid]],
                    uint2 lid [[thread_position_in_threadgroup]]) {
    threadgroup int part[8][8][128];  // [K slice][row m][column in group]
    uint n0 = gid.x * 4;
    uint ks = (K + 7) / 8, kb = lid.y * ks, ke = min(K, kb + ks);
    int acc[8][4] = {{0}};
    for (uint k = kb; k < ke; k++) {
        int w[4];
        for (uint j = 0; j < 4; j++)
            w[j] = (n0 + j < N) ? int(W[k * N + n0 + j]) : 0;
        for (uint m = 0; m < M; m++) {
            int a = int(A[m * K + k]);
            for (uint j = 0; j < 4; j++) acc[m][j] += a * w[j];
        }
    }
    for (uint m = 0; m < M; m++)
        for (uint j = 0; j < 4; j++) part[lid.y][m][lid.x * 4 + j] = acc[m][j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y == 0) {
        for (uint m = 0; m < M; m++)
            for (uint j = 0; j < 4; j++) {
                int s = 0;
                for (uint t = 0; t < 8; t++) s += part[t][m][lid.x * 4 + j];
                if (n0 + j < N) C[m * N + n0 + j] = s;
            }
    }
}

// 16x16 threads; each computes a 4x4 block of a 64x64 output tile.
// K advances 32 at a time through threadgroup memory.
kernel void mm_tiled(device const char* A [[buffer(0)]],
                     device const char* W [[buffer(1)]],
                     device int* C [[buffer(2)]],
                     constant uint& M [[buffer(3)]],
                     constant uint& K [[buffer(4)]],
                     constant uint& N [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint2 lid [[thread_position_in_threadgroup]],
                     uint li [[thread_index_in_threadgroup]]) {
    threadgroup char As[64][33];  // +1 column avoids bank conflicts
    threadgroup char Ws[32][64];
    uint r0 = tg.y * 64, c0 = tg.x * 64;
    int acc[4][4] = {{0}};
    for (uint k0 = 0; k0 < K; k0 += 32) {
        for (uint i = li; i < 64 * 32; i += 256) {
            uint r = i / 32, k = i % 32;
            uint gr = r0 + r, gk = k0 + k;
            As[r][k] = (gr < M && gk < K) ? A[gr * K + gk] : char(0);
            uint wk = i / 64, wc = i % 64;
            uint gk2 = k0 + wk, gc = c0 + wc;
            Ws[wk][wc] = (gk2 < K && gc < N) ? W[gk2 * N + gc] : char(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 32; k++) {
            int a[4], w[4];
            for (uint i = 0; i < 4; i++) a[i] = int(As[lid.y * 4 + i][k]);
            for (uint j = 0; j < 4; j++) w[j] = int(Ws[k][lid.x + 16 * j]);
            for (uint i = 0; i < 4; i++)
                for (uint j = 0; j < 4; j++) acc[i][j] += a[i] * w[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) {
            uint r = r0 + lid.y * 4 + i, c = c0 + lid.x + 16 * j;
            if (r < M && c < N) C[r * N + c] = acc[i][j];
        }
}
"""

_lib = None
_status: tuple[bool, str] | None = None


def metal_status() -> tuple[bool, str]:
    """(available, reason). Compiles the kernels once to be sure."""
    global _lib, _status
    if _status is not None:
        return _status
    try:
        import torch
    except ImportError:
        _status = (False, "torch is not installed")
        return _status
    if not (getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()):
        _status = (False, "no MPS (Apple GPU) device")
    elif not hasattr(torch.mps, "compile_shader"):
        _status = (False, f"torch {torch.__version__} lacks "
                          "torch.mps.compile_shader")
    else:
        try:
            _lib = torch.mps.compile_shader(SOURCE)
            _status = (True, "")
        except Exception as e:  # compiler or driver problem
            _status = (False, f"Metal compile failed: {e}")
    return _status


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def _dispatch(ta, tw, out, M: int, K: int, N: int) -> None:
    if M <= GEMV_MAX_M:
        _lib.mm_gemv(ta, tw, out, M, K, N,
                     threads=(_round_up(_round_up(N, 4) // 4, 32), 8),
                     group_size=(32, 8))
    else:
        # One 16x16 threadgroup per 64x64 output tile.
        _lib.mm_tiled(ta, tw, out, M, K, N,
                      threads=(_round_up(N, 64) // 4, _round_up(M, 64) // 4),
                      group_size=(TILE, TILE))


def _check(a: np.ndarray, w: np.ndarray) -> tuple[int, int, int]:
    assert a.dtype == np.int8 and w.dtype == np.int8, "int8 inputs only"
    assert a.ndim == 2 and w.ndim == 2 and a.shape[1] == w.shape[0]
    assert a.shape[1] <= K_MAX, "int32 accumulator could overflow"
    check_no_minus_128(a, w)
    M, K, N = a.shape[0], a.shape[1], w.shape[1]
    # The kernels index with 32-bit uint.
    assert max(M * K, K * N, M * N) < 2**32, (
        "matrix too large for the Metal kernels (an index would pass 2**32)")
    return M, K, N


def _upload(a, w):
    import torch

    ta = torch.from_numpy(np.ascontiguousarray(a)).to("mps")
    tw = torch.from_numpy(np.ascontiguousarray(w)).to("mps")
    return ta, tw


def metal_matmul(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Full cost: upload a and w, run, sync, download. Nothing is cached."""
    import torch

    ok, reason = metal_status()
    if not ok:
        raise RuntimeError(f"Metal unavailable: {reason}")
    M, K, N = _check(a, w)
    ta, tw = _upload(a, w)
    out = torch.empty((M, N), dtype=torch.int32, device="mps")
    _dispatch(ta, tw, out, M, K, N)
    return out.cpu().numpy()  # .cpu() waits for the GPU


def _prepare(a: np.ndarray, w: np.ndarray) -> Callable[[], object]:
    """Upload once; the closure runs only the kernel and waits for it."""
    import torch

    M, K, N = _check(a, w)
    ta, tw = _upload(a, w)
    out = torch.empty((M, N), dtype=torch.int32, device="mps")
    torch.mps.synchronize()

    def run():
        _dispatch(ta, tw, out, M, K, N)
        torch.mps.synchronize()
        return out
    return run


def _finish(out) -> np.ndarray:
    return out.cpu().numpy()


def matmul_with_fallback(a: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, str]:
    """Metal if available, else the exact CPU path. Returns (out, device)."""
    if metal_status()[0]:
        return metal_matmul(a, w), "metal"
    return golden.int8_matmul(a, w), "cpu"


class AutoChooser:
    """Per (M, K, N): time every option once, then always use the fastest.

    Timing is the full cost of a call (min of two runs after one warm-up).
    """

    def __init__(self, options: dict[str, Callable]):
        self.options = options
        self.choice: dict[tuple[int, int, int], str] = {}

    def __call__(self, a: np.ndarray, w: np.ndarray) -> np.ndarray:
        key = (a.shape[0], a.shape[1], w.shape[1])
        if key not in self.choice:
            best, best_t = None, float("inf")
            for name, fn in self.options.items():
                fn(a, w)
                t = float("inf")
                for _ in range(2):
                    t0 = time.perf_counter()
                    fn(a, w)
                    t = min(t, time.perf_counter() - t0)
                if t < best_t:
                    best, best_t = name, t
            self.choice[key] = best
        return self.options[self.choice[key]](a, w)


def make_backend() -> Backend:
    ok, reason = metal_status()
    return Backend("metal", metal_matmul, ok, reason, prepare=_prepare,
                   finish=_finish,
                   note="custom Metal kernels via torch.mps.compile_shader")


def make_auto_backend() -> Backend:
    opts = {"numpy-blas": golden.int8_matmul}
    if metal_status()[0]:
        opts["metal"] = metal_matmul
    chooser = AutoChooser(opts)
    return Backend("auto", chooser, True,
                   note="per-shape fastest of " + " / ".join(opts)
                        + " (full cost); compute-only = full cost")


register(make_backend)
register(make_auto_backend)
