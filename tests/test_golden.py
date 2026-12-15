import numpy as np
import torch

from tiny_accel.data import CharVocab
from tiny_accel.golden import (FloatOps, Int8Ops, forward, int8_matmul,
                               params_from_state_dict, quantize)
from tiny_accel.model import GPT, GPTConfig

SMALL = dict(vocab_size=11, block_size=16, n_layer=2, n_head=4, n_embd=32,
             dropout=0.0)


def small_model():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**SMALL)).eval()
    # Bigger-than-default weights so logits are not all near zero.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    return model, params_from_state_dict(model.state_dict())


def test_vocab_roundtrip():
    v = CharVocab.from_text("hello world\n")
    assert v.decode(v.encode("low\n")) == "low\n"


def test_int8_matmul_is_exact():
    rng = np.random.default_rng(0)
    a = rng.integers(-127, 128, size=(3, 5, 512), dtype=np.int8)
    b = rng.integers(-127, 128, size=(512, 7), dtype=np.int8)
    ref = np.matmul(a.astype(np.int64), b.astype(np.int64))
    out = int8_matmul(a, b)
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, ref)


def test_quantize_error_within_half_step():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 64)).astype(np.float32)
    q, s = quantize(x, axis=-1)
    assert q.dtype == np.int8 and np.abs(q).max() <= 127
    assert np.all(np.abs(q * s - x) <= s / 2 + 1e-6)


def test_numpy_float_matches_torch():
    model, P = small_model()
    idx = np.random.default_rng(2).integers(0, 11, size=(2, 16))
    with torch.no_grad():
        ref = model(torch.from_numpy(idx))[0].numpy()
    out = forward(idx, P, SMALL, FloatOps(P, SMALL))
    np.testing.assert_allclose(out, ref, atol=1e-4, rtol=1e-4)


def test_int8_close_to_float():
    _, P = small_model()
    idx = np.random.default_rng(3).integers(0, 11, size=(2, 16))
    f = forward(idx, P, SMALL, FloatOps(P, SMALL))
    q = forward(idx, P, SMALL, Int8Ops(P, SMALL))
    rel = np.abs(q - f).max() / np.abs(f).max()
    assert rel < 0.05, rel


def test_int8_ops_uses_pluggable_matmul():
    _, P = small_model()
    calls = []

    def spy(a, b):
        calls.append((a.shape, b.shape))
        return int8_matmul(a, b)

    idx = np.zeros((1, 4), dtype=np.int64)
    ref = forward(idx, P, SMALL, Int8Ops(P, SMALL))
    out = forward(idx, P, SMALL, Int8Ops(P, SMALL, int_matmul=spy))
    np.testing.assert_array_equal(out, ref)
    # per layer: qkv, QK^T, PV, proj, fc, out = 6; plus the head
    assert len(calls) == SMALL["n_layer"] * 6 + 1
