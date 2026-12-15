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

Two modes give identical results and cycle counts:
* "cycle": steps every register every cycle (slow, the ground truth)
* "fast":  numpy result + the closed-form cycle count (for big sweeps)
"""

import math
from dataclasses import dataclass

import numpy as np

QMAX = 127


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


def matmul(A: np.ndarray, W: np.ndarray, cfg: ArrayConfig,
           stats: Stats | None = None, mode: str = "cycle") -> np.ndarray:
    """Tile A (M, K) @ W (K, N) onto the array. Exact int32 result."""
    assert A.dtype == np.int8 and W.dtype == np.int8
    assert mode in ("cycle", "fast")
    M, K = A.shape
    K2, N = W.shape
    assert K == K2
    assert K * QMAX * QMAX < 2**31, "int32 accumulator could overflow"
    R, C = cfg.rows, cfg.cols

    if mode == "fast":
        acc = np.matmul(A.astype(np.int64), W.astype(np.int64))
        acc = acc.astype(np.int32)
        cycles = analytic_cycles(M, K, N, cfg)
        tiles = math.ceil(K / R) * math.ceil(N / C)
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
