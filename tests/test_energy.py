from dataclasses import replace

import pytest

from tiny_accel.chip import ChipConfig
from tiny_accel.compiler import (MatmulOp, cost, decode_schedule,
                                 prefill_schedule)
from tiny_accel.energy import (SRAM_BANK_PJ, EnergyConfig, area_mm2,
                               energy_pj, matmul_bytes)

CFG = dict(vocab_size=65, block_size=128, n_layer=4, n_head=4, n_embd=128,
           dropout=0.0)


def test_mac_energy_matches_constant():
    chip = ChipConfig()
    rep = cost(decode_schedule(CFG, 10), CFG, chip)
    e = energy_pj(rep, CFG, chip)
    assert e["MACs"] == pytest.approx(rep.macs * EnergyConfig().mac_int8_pj)
    assert e["total"] == pytest.approx(
        sum(v for k, v in e.items() if k != "total"))


def test_decode_weight_bytes_equal_model_size():
    chip = ChipConfig()
    rep = cost(decode_schedule(CFG, 0), CFG, chip)
    w = sum(matmul_bytes(op, u, chip)[0]
            for op, u in rep.entries
            if isinstance(op, MatmulOp) and op.static)
    C, V = 128, 65
    assert w == 4 * (C * 3 * C + C * C + 2 * C * 4 * C) + C * V


def test_systolic_reuses_weights_gemv_does_not():
    op = MatmulOp("x", 1, 128, 128, 512, True)
    chip = ChipConfig()
    assert matmul_bytes(op, "systolic", chip)[0] == 128 * 512
    assert matmul_bytes(op, "gemv", chip)[0] == 128 * 128 * 512


def test_dram_costs_more_energy_than_sram():
    chip = ChipConfig()
    small = replace(chip, sram_bytes=64 * 1024)
    a = energy_pj(cost(decode_schedule(CFG, 5), CFG, chip), CFG, chip)
    b = energy_pj(cost(decode_schedule(CFG, 5), CFG, small), CFG, small)
    assert b["weight reads"] > 20 * a["weight reads"]


def test_forced_units_and_overhead():
    chip = ChipConfig()
    sched = prefill_schedule(CFG, 128)
    g = cost(sched, CFG, chip, force_unit="gemv")
    s = cost(sched, CFG, chip, force_unit="systolic")
    assert {u for _, u, _ in g.lines} == {"gemv", "vector"}
    assert {u for _, u, _ in s.lines} == {"systolic", "vector"}
    base = cost(decode_schedule(CFG, 3), CFG, chip)
    slow = cost(decode_schedule(CFG, 3), CFG,
                replace(chip, op_overhead_cycles=10))
    n_instances = sum(getattr(op, "count", 1) for op, _ in base.entries)
    assert slow.cycles - base.cycles == 10 * n_instances


def test_sram_bank_energy_scales_only_sram_reads():
    chip = ChipConfig()
    rep = cost(decode_schedule(CFG, 127), CFG, chip)
    small, big = (energy_pj(rep, CFG, chip,
                            EnergyConfig(sram_pj_per_byte=pj / 8))
                  for pj in (SRAM_BANK_PJ["32 KB"], SRAM_BANK_PJ["1 MB"]))
    assert small == energy_pj(rep, CFG, chip)  # 32 KB banks are the default
    for k in ("weight reads", "KV reads"):
        assert big[k] == pytest.approx(small[k] * 14 / 8.5)
    for k in ("MACs", "activations", "vector math"):
        assert big[k] == small[k]


def test_kv_reads_cost_dram_energy_when_cache_does_not_fit():
    chip = ChipConfig()
    tiny = replace(chip, sram_bytes=1024)
    a = energy_pj(cost(decode_schedule(CFG, 127), CFG, chip), CFG, chip)
    b = energy_pj(cost(decode_schedule(CFG, 127), CFG, tiny), CFG, tiny)
    assert b["KV reads"] > 20 * a["KV reads"]


def test_sram_area_uses_published_density():
    # 1 MiB is 8 Mib, at 31.8 Mib/mm^2.
    a = area_mm2(replace(ChipConfig(), sram_bytes=2**20))
    assert a["SRAM"][0] == pytest.approx(8 / 31.8)


def test_area_ranges_are_ordered():
    a = area_mm2(ChipConfig())
    for k in ("SRAM", "compute", "total"):
        assert 0 < a[k][0] < a[k][1]
    assert a["peak TOPS"] == pytest.approx(2048 * 2 * 1e9 / 1e12)
