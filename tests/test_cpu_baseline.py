import numpy as np
import pytest
import torch

from tiny_accel.cpu_baseline import NativeDecoder, load_library
from tiny_accel.golden import (Int8Ops, KVCache, decode_step,
                               params_from_state_dict)
from tiny_accel.model import GPT, GPTConfig

try:
    load_library()
except RuntimeError as e:
    if "compile failed" in str(e):
        raise
    pytest.skip(str(e), allow_module_level=True)

SMALL = dict(vocab_size=11, block_size=20, n_layer=2, n_head=4, n_embd=32,
             dropout=0.0)
FULL = dict(vocab_size=65, block_size=128, n_layer=4, n_head=4, n_embd=128,
            dropout=0.0)


def make_params(cfg):
    torch.manual_seed(0)
    model = GPT(GPTConfig(**cfg)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    return params_from_state_dict(model.state_dict())


@pytest.mark.parametrize("cfg", [SMALL, FULL], ids=["small", "full"])
def test_native_logits_match_golden_int8(cfg):
    P = make_params(cfg)
    ops, cache = Int8Ops(P, cfg), KVCache(cfg["n_layer"])
    dec = NativeDecoder(P, cfg)
    idx = np.random.default_rng(3).integers(0, cfg["vocab_size"],
                                            size=cfg["block_size"])
    gold = np.stack([decode_step(int(t), cache, P, cfg, ops) for t in idx])
    out = np.stack([dec.step(int(t), i) for i, t in enumerate(idx)])
    err = np.abs(out - gold).max(-1) / np.abs(gold).max()
    # Until a rounding flip, native and golden agree to float precision.
    assert err[0] < 1e-5 and np.median(err[:16]) < 1e-5
    # Later, a last-bit float difference can move a value on a rounding
    # boundary by one int8 step. Golden drifts as much (about 1.7%) when its
    # own fp32 parameters are nudged by 1e-7.
    assert err.max() < 0.03
    assert (out.argmax(-1) == gold.argmax(-1)).mean() > 0.95


def test_generate_is_greedy_and_repeatable():
    dec = NativeDecoder(make_params(FULL), FULL)
    out = dec.generate(0, 40)
    tok, expected = 0, []
    for pos in range(40):
        tok = int(dec.step(tok, pos).argmax())
        expected.append(tok)
    assert out.tolist() == expected
    # A longer earlier run leaves stale cache entries; they must not matter.
    dec.generate(5, 128)
    assert dec.generate(0, 40).tolist() == expected


def test_out_of_range_inputs_are_rejected():
    dec = NativeDecoder(make_params(SMALL), SMALL)
    for call in (lambda: dec.step(11, 0), lambda: dec.step(0, 20),
                 lambda: dec.generate(0, 21), lambda: dec.generate(-1, 2)):
        with pytest.raises(ValueError):
            call()
