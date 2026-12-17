import numpy as np
import pytest
import torch

from tiny_accel.golden import (Int8Ops, forward, int8_matmul,
                               params_from_state_dict)
from tiny_accel.model import GPT, GPTConfig
from tiny_accel.systolic import (ArrayConfig, Stats, SystolicArray,
                                 analytic_cycles, matmul, run_tile)

rng = np.random.default_rng(0)


def rand_i8(*shape):
    return rng.integers(-127, 128, size=shape, dtype=np.int8)


def ref(a, b):
    return np.matmul(a.astype(np.int64), b.astype(np.int64))


def test_single_tile_matches_numpy():
    cfg = ArrayConfig(4, 3)
    A, W = rand_i8(5, 4), rand_i8(4, 3)
    out, cycles = run_tile(A, W, cfg)
    np.testing.assert_array_equal(out, ref(A, W))
    assert cycles == 4 + (5 + 4 + 3 - 2)


@pytest.mark.parametrize("M,K,N,R,C", [
    (7, 10, 9, 4, 4),     # ragged edges in K and N
    (1, 33, 17, 8, 8),    # decode-style single row
    (20, 16, 16, 16, 16), # exactly one tile
    (3, 5, 40, 8, 4),     # K smaller than the array
])
def test_tiled_matmul_exact_and_cycles(M, K, N, R, C):
    cfg = ArrayConfig(R, C)
    A, W = rand_i8(M, K), rand_i8(K, N)
    s = Stats()
    out = matmul(A, W, cfg, s, mode="cycle")
    np.testing.assert_array_equal(out, ref(A, W))
    assert s.cycles == analytic_cycles(M, K, N, cfg)
    assert s.macs == M * K * N
    assert 0 < s.utilization(cfg) <= 1


def test_fast_mode_matches_cycle_mode():
    cfg = ArrayConfig(8, 8)
    A, W = rand_i8(9, 20), rand_i8(20, 11)
    s1, s2 = Stats(), Stats()
    o1 = matmul(A, W, cfg, s1, mode="cycle")
    o2 = matmul(A, W, cfg, s2, mode="fast")
    np.testing.assert_array_equal(o1, o2)
    assert (s1.cycles, s1.tiles, s1.macs) == (s2.cycles, s2.tiles, s2.macs)


def test_int_matmul_broadcasting():
    arr = SystolicArray(ArrayConfig(4, 4))
    a, b = rand_i8(2, 3, 5, 8), rand_i8(2, 3, 8, 6)
    np.testing.assert_array_equal(arr.int_matmul(a, b), int8_matmul(a, b))
    a2, w = rand_i8(2, 5, 8), rand_i8(8, 6)
    np.testing.assert_array_equal(arr.int_matmul(a2, w), int8_matmul(a2, w))


def test_full_gpt_forward_on_array_is_bit_exact():
    cfg = dict(vocab_size=11, block_size=16, n_layer=2, n_head=4,
               n_embd=32, dropout=0.0)
    torch.manual_seed(0)
    model = GPT(GPTConfig(**cfg)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    P = params_from_state_dict(model.state_dict())
    idx = np.random.default_rng(5).integers(0, 11, size=(1, 6))

    golden = forward(idx, P, cfg, Int8Ops(P, cfg))
    arr = SystolicArray(ArrayConfig(8, 8), mode="cycle")
    out = forward(idx, P, cfg, Int8Ops(P, cfg, int_matmul=arr.int_matmul))
    np.testing.assert_array_equal(out, golden)
    # per layer: 4 linears + (QK^T and PV) once per head; plus the head
    per_layer = 4 + 2 * cfg["n_head"]
    assert arr.stats.cycles > 0
    assert arr.stats.matmuls == cfg["n_layer"] * per_layer + 1


@pytest.mark.parametrize("R,C", [(8, 8), (32, 32), (4, 8)])
@pytest.mark.parametrize("M,K,N", [(1, 1, 1), (7, 33, 40), (1, 96, 1),
                                   (7, 96, 40)])
def test_batched_matches_cycle_mode(M, K, N, R, C):
    rng = np.random.default_rng(M * 1000 + K * 10 + N)
    A = rng.integers(-127, 128, (M, K), dtype=np.int8)
    W = rng.integers(-127, 128, (K, N), dtype=np.int8)
    cfg = ArrayConfig(R, C)
    s1, s2 = Stats(), Stats()
    out1 = matmul(A, W, cfg, s1, mode="cycle")
    out2 = matmul(A, W, cfg, s2, mode="cycle-batched")
    assert np.array_equal(out1, out2)
    assert (s1.cycles, s1.tiles, s1.macs) == (s2.cycles, s2.tiles, s2.macs)


def test_batched_chunking_matches(monkeypatch):
    import tiny_accel.systolic as S

    monkeypatch.setattr(S, "TILE_CHUNK", 3)  # force several chunks
    rng = np.random.default_rng(9)
    A = rng.integers(-127, 128, (5, 70), dtype=np.int8)
    W = rng.integers(-127, 128, (70, 50), dtype=np.int8)
    cfg = ArrayConfig(16, 16)
    assert np.array_equal(matmul(A, W, cfg, mode="cycle-batched"),
                          matmul(A, W, cfg, mode="cycle"))


def test_fast_mode_still_exact_at_k_max_edge():
    from tiny_accel.reference import K_MAX

    A = np.full((1, K_MAX), 127, np.int8)
    W = np.full((K_MAX, 2), -127, np.int8)
    out = matmul(A, W, ArrayConfig(32, 32), mode="fast")
    assert out.tolist() == [[-127 * 127 * K_MAX] * 2]
