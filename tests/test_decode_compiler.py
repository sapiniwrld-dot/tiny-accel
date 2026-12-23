from dataclasses import replace

import numpy as np
import pytest
import torch

from tiny_accel.chip import ChipConfig, footprint
from tiny_accel.compiler import (MatmulTrace, cost, decode_schedule,
                                 matmul_signature, prefill_schedule)
from tiny_accel.golden import (FloatOps, Int8Ops, KVCache, decode_step,
                               forward, generate_cached,
                               params_from_state_dict)
from tiny_accel.model import GPT, GPTConfig
from tiny_accel.systolic import ArrayConfig, SystolicArray

CFG = dict(vocab_size=11, block_size=16, n_layer=2, n_head=4, n_embd=32,
           dropout=0.0)


@pytest.fixture(scope="module")
def P():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**CFG)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    return params_from_state_dict(model.state_dict())


IDX = np.random.default_rng(7).integers(0, 11, size=(1, 12))


def decode_all(P, ops):
    cache = KVCache(CFG["n_layer"])
    return np.stack([decode_step(int(t), cache, P, CFG, ops)
                     for t in IDX[0]])


def test_float_decode_matches_full_forward(P):
    full = forward(IDX, P, CFG, FloatOps(P, CFG))[0]
    np.testing.assert_allclose(decode_all(P, FloatOps(P, CFG)), full,
                               atol=1e-4, rtol=1e-4)


def test_int8_decode_matches_full_forward(P):
    full = forward(IDX, P, CFG, Int8Ops(P, CFG))[0]
    dec = decode_all(P, Int8Ops(P, CFG))
    assert np.abs(dec - full).max() / np.abs(full).max() < 1e-2
    assert (dec.argmax(-1) == full.argmax(-1)).all()


def test_decode_on_systolic_array_is_bit_exact(P):
    golden = decode_all(P, Int8Ops(P, CFG))
    arr = SystolicArray(ArrayConfig(8, 8), mode="cycle")
    out = decode_all(P, Int8Ops(P, CFG, int_matmul=arr.int_matmul))
    np.testing.assert_array_equal(out, golden)


@pytest.mark.parametrize("pos", [0, 5, 11])
def test_decode_schedule_matches_trace(P, pos):
    cache = KVCache(CFG["n_layer"])
    ops = Int8Ops(P, CFG)
    for t in IDX[0, :pos]:
        decode_step(int(t), cache, P, CFG, ops)
    tr = MatmulTrace()
    ops.int_matmul = tr.int_matmul
    decode_step(int(IDX[0, pos]), cache, P, CFG, ops)
    assert sorted(tr.calls) == matmul_signature(decode_schedule(CFG, pos))


def test_prefill_schedule_matches_trace(P):
    tr = MatmulTrace()
    forward(IDX, P, CFG, Int8Ops(P, CFG, int_matmul=tr.int_matmul))
    T = IDX.shape[1]
    assert sorted(tr.calls) == matmul_signature(prefill_schedule(CFG, T))


def test_schedule_macs_match_golden_count(P):
    ops = Int8Ops(P, CFG)
    forward(IDX, P, CFG, ops)
    rep = cost(prefill_schedule(CFG, IDX.shape[1]), CFG, ChipConfig())
    assert rep.macs == ops.macs


def test_unit_choice_and_dram_penalty():
    cfg = dict(CFG, n_embd=128, block_size=128, n_layer=4)
    chip = ChipConfig()
    dec = cost(decode_schedule(cfg, 127), cfg, chip)
    units = {name: unit for name, unit, _ in dec.lines}
    assert units["L0.fc"] == "gemv"          # one token: GEMV wins
    # 128 tokens with scarce SRAM bandwidth: the array's weight reuse wins
    narrow = replace(chip, sram_bytes_per_cycle=256)
    pre = cost(prefill_schedule(cfg, 128), cfg, narrow)
    units = {name: unit for name, unit, _ in pre.lines}
    assert units["L0.fc"] == "systolic"
    assert dec.weights_in_sram
    tiny_sram = replace(chip, sram_bytes=64 * 1024)
    slow = cost(decode_schedule(cfg, 127), cfg, tiny_sram)
    assert not slow.weights_in_sram and slow.cycles > dec.cycles


def test_kv_cache_moves_to_dram_only_when_it_does_not_fit():
    cfg = dict(CFG, n_embd=128, block_size=128, n_layer=4)
    sched = decode_schedule(cfg, 127)

    def qk_cycles(sram_bytes):
        rep = cost(sched, cfg, replace(ChipConfig(), sram_bytes=sram_bytes))
        return {name: cyc for name, _, cyc in rep.lines}["L0.qk"]

    # 256 KiB holds the 144 KiB KV cache (with scales) but not the weights.
    assert qk_cycles(256 * 1024) == qk_cycles(8 * 2**20)
    assert qk_cycles(1024) > qk_cycles(256 * 1024)


def test_low_sram_bandwidth_slows_vector_ops_and_activations():
    cfg = dict(CFG, n_embd=128, block_size=128, n_layer=4)
    sched = prefill_schedule(cfg, 128)
    wide, mid, narrow = (
        cost(sched, cfg, replace(ChipConfig(), sram_bytes_per_cycle=b),
             force_unit="systolic").cycles_by_unit
        for b in (2048, 256, 16))
    assert wide["vector"] < mid["vector"] < narrow["vector"]
    assert narrow["systolic"] > wide["systolic"]


def test_generate_cached_rejects_empty_prompt(P):
    with pytest.raises(ValueError, match="start_ids"):
        generate_cached([], P, CFG, FloatOps(P, CFG), 3,
                        np.random.default_rng(0))


def test_footprint_counts_weights():
    fp = footprint(dict(CFG))
    C = CFG["n_embd"]
    lin = (C * 3 * C + C * C + C * 4 * C + 4 * C * C) * 2 + C * 11
    assert fp["linear weights (int8)"] == lin
    assert fp["total"] > lin
