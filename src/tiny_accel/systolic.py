"""Cycle-level model of a weight-stationary int8 systolic array.

Layout: an R x C grid of processing elements (PEs). PE(i, j) holds one int8
weight W[i, j]. To compute A (M x K) @ W (K x N):

* W is cut into tiles of R x C (zero-padded at the edges).
* For each tile: load the weights (R cycles, one row per cycle), then stream
  the M rows of A in from the left, skewed so row m's element i enters
  array row i at cycle m + i.
* Activations move right one PE per cycle; partial sums move down one PE
  per cycle. PE(i, j) does: psum_out = psum_in + a * w   (int32).
* The finished sum for (m, j) leaves the bottom of column j at cycle
  m + (R - 1) + j. Partial results of successive K-tiles are added in an
  int32 accumulator buffer.

Cycles per tile = R (weight load) + M + R + C - 2 (stream + drain).
v1 does not overlap weight loading with streaming (no double buffering).

Three modes give identical results and cycle counts:
* "cycle":         steps every register every cycle, one tile at a time
                   (slow, the original ground truth; kept unchanged)
* "cycle-batched": the same register-level steps, applied to many tiles at
                   once as one 3-D array (much faster, same semantics)
* "fast":          exact int8 result via golden.int8_matmul + the
                   closed-form cycle count (for big sweeps)
"""

import math
from dataclasses import dataclass

import numpy as np

QMAX = 127
TILE_CHUNK = 2048  # tiles stepped together in "cycle-batched" mode


@dataclass(frozen=True)
class ArrayConfig:
    rows: int = 16  # K slice per tile
    cols: int = 16  # N slice per tile


@dataclass
class Stats:
    cycles: int = 0
    tiles: int = 0
    macs: int = 0  # useful multiply-accumulates (excludes zero padding)
    matmuls: int = 0

    def utilization(self, cfg: ArrayConfig) -> float:
        peak = self.cycles * cfg.rows * cfg.cols
        return self.macs / peak if peak else 0.0


def tile_cycles(M: int, cfg: ArrayConfig) -> int:
    return cfg.rows + (M + cfg.rows + cfg.cols - 2)


def analytic_cycles(M: int, K: int, N: int, cfg: ArrayConfig) -> int:
    tiles = math.ceil(K / cfg.rows) * math.ceil(N / cfg.cols)
    return tiles * tile_cycles(M, cfg)


def run_tile(A: np.ndarray, W: np.ndarray, cfg: ArrayConfig):
    """Simulate one tile register by register.

    A: (M, rows) int8, W: (rows, cols) int8, both already zero-padded.
    Returns (out int32 (M, cols), cycles including the weight load).
    """
    R, C = cfg.rows, cfg.cols
    M = A.shape[0]
    assert A.shape == (M, R) and W.shape == (R, C)
    w = W.astype(np.int32)
    A32 = A.astype(np.int32)
    a_reg = np.zeros((R, C), np.int32)  # activation held in each PE
    p_reg = np.zeros((R, C), np.int32)  # partial sum leaving each PE
    out = np.zeros((M, C), np.int32)
    rows = np.arange(R)
    cols = np.arange(C)
    zero_row = np.zeros((1, C), np.int32)

    stream = M + R + C - 2
    for t in range(stream):
        m_in = t - rows  # which A row enters each array row this cycle
        ok = (m_in >= 0) & (m_in < M)
        left = np.zeros(R, np.int32)
        left[ok] = A32[m_in[ok], rows[ok]]
        a_reg = np.concatenate([left[:, None], a_reg[:, :-1]], axis=1)
        p_in = np.concatenate([zero_row, p_reg[:-1]], axis=0)
        p_reg = p_in + a_reg * w
        m_out = t - (R - 1) - cols  # which output row leaves each column
        ok = (m_out >= 0) & (m_out < M)
        out[m_out[ok], cols[ok]] = p_reg[R - 1, ok]
    return out, R + stream


def run_tiles_batched(A_tiles: np.ndarray, W_tiles: np.ndarray,
                      cfg: ArrayConfig):
    """run_tile for T independent tiles at once.

    A_tiles: (T, M, rows) int8, W_tiles: (T, rows, cols) int8.
    Returns (out int32 (T, M, cols), cycles summed over the T tiles, as if
    they ran one after another like run_tile).
    """
    R, C = cfg.rows, cfg.cols
    T, M, _ = A_tiles.shape
    assert A_tiles.shape == (T, M, R) and W_tiles.shape == (T, R, C)
    w = W_tiles.astype(np.int32)
    A32 = A_tiles.astype(np.int32)
    a_reg = np.zeros((T, R, C), np.int32)
    p_reg = np.zeros((T, R, C), np.int32)
    out = np.zeros((T, M, C), np.int32)
    rows = np.arange(R)
    cols = np.arange(C)

    stream = M + R + C - 2
    for t in range(stream):
        m_in = t - rows
        ok = (m_in >= 0) & (m_in < M)
        # Activations move right one PE; a new column enters on the left.
        a_reg[:, :, 1:] = a_reg[:, :, :-1].copy()
        a_reg[:, :, 0] = 0
        a_reg[:, rows[ok], 0] = A32[:, m_in[ok], rows[ok]]
        # Partial sums move down one PE; zeros enter at the top.
        p_reg[:, 1:, :] = p_reg[:, :-1, :].copy()
        p_reg[:, 0, :] = 0
        p_reg += a_reg * w
        m_out = t - (R - 1) - cols
        ok = (m_out >= 0) & (m_out < M)
        out[:, m_out[ok], cols[ok]] = p_reg[:, R - 1, cols[ok]]
    return out, T * (R + stream)


def _matmul_cycle_batched(A, W, cfg: ArrayConfig):
    M, K = A.shape
    N = W.shape[1]
    R, C = cfg.rows, cfg.cols
    nk, nn = math.ceil(K / R), math.ceil(N / C)
    Ap = np.zeros((M, nk * R), np.int8)
    Ap[:, :K] = A
    Wp = np.zeros((nk * R, nn * C), np.int8)
    Wp[:K, :N] = W
    # Tile t = (k index, n index), in the same order as "cycle" mode.
    A_k = Ap.reshape(M, nk, R).transpose(1, 0, 2)              # (nk, M, R)
    W_kn = Wp.reshape(nk, R, nn, C).transpose(0, 2, 1, 3)      # (nk, nn, R, C)
    W_tiles = W_kn.reshape(nk * nn, R, C)
    k_of = np.repeat(np.arange(nk), nn)
    n_of = np.tile(np.arange(nn), nk)
    acc = np.zeros((M, nn * C), np.int32)
    cycles = 0
    for s in range(0, nk * nn, TILE_CHUNK):
        sl = slice(s, s + TILE_CHUNK)
        out, cyc = run_tiles_batched(A_k[k_of[sl]], W_tiles[sl], cfg)
        cycles += cyc
        for j, n in enumerate(n_of[sl]):
            acc[:, n * C:(n + 1) * C] += out[j]
    return acc[:, :N], cycles, nk * nn


def matmul(A: np.ndarray, W: np.ndarray, cfg: ArrayConfig,
           stats: Stats | None = None, mode: str = "cycle") -> np.ndarray:
    """Tile A (M, K) @ W (K, N) onto the array. Exact int32 result."""
    assert A.dtype == np.int8 and W.dtype == np.int8
    assert mode in ("cycle", "cycle-batched", "fast")
    M, K = A.shape
    K2, N = W.shape
    assert K == K2
    assert K * QMAX * QMAX < 2**31, "int32 accumulator could overflow"
    R, C = cfg.rows, cfg.cols

    if mode == "fast":
        from .golden import int8_matmul

        acc = int8_matmul(A, W)
        cycles = analytic_cycles(M, K, N, cfg)
        tiles = math.ceil(K / R) * math.ceil(N / C)
    elif mode == "cycle-batched":
        acc, cycles, tiles = _matmul_cycle_batched(A, W, cfg)
    else:
        acc = np.zeros((M, N), np.int32)
        cycles = tiles = 0
        for k0 in range(0, K, R):
            kk = min(R, K - k0)
            At = np.zeros((M, R), np.int8)
            At[:, :kk] = A[:, k0 : k0 + kk]
            for n0 in range(0, N, C):
                nn = min(C, N - n0)
                Wt = np.zeros((R, C), np.int8)
                Wt[:kk, :nn] = W[k0 : k0 + kk, n0 : n0 + nn]
                out, cyc = run_tile(At, Wt, cfg)
                acc[:, n0 : n0 + nn] += out[:, :nn]
                cycles += cyc
                tiles += 1

    if stats is not None:
        stats.cycles += cycles
        stats.tiles += tiles
        stats.macs += M * K * N
        stats.matmuls += 1
    return acc


class SystolicArray:
    """Drop-in `int_matmul` for golden.Int8Ops that also counts cycles."""

    def __init__(self, cfg: ArrayConfig = ArrayConfig(), mode: str = "cycle"):
        self.cfg = cfg
        self.mode = mode
        self.stats = Stats()

    def int_matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if b.ndim == 2:  # linear layer: every token row shares the weights
            lead = a.shape[:-1]
            flat = a.reshape(-1, a.shape[-1])
            out = matmul(flat, b, self.cfg, self.stats, self.mode)
            return out.reshape(*lead, b.shape[-1])
        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        a = np.broadcast_to(a, batch + a.shape[-2:])
        b = np.broadcast_to(b, batch + b.shape[-2:])
        out = np.empty(batch + (a.shape[-2], b.shape[-1]), np.int32)
        for i in np.ndindex(*batch):
            out[i] = matmul(a[i], b[i], self.cfg, self.stats, self.mode)
        return out
