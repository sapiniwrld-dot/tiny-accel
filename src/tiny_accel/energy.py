"""Energy and area estimates for the modeled chip, from published constants.

Sources (see docs/sources.md for quotes and links):
[J21] Jouppi et al., "Ten Lessons From Three Generations Shaped Google's
      TPUv4i", ISCA 2021, Table 2: energy per op at 7 nm.
[OC17] O'Connor et al., "Fine-Grained DRAM", MICRO 2017: HBM2 ~3.97 pJ/bit.
[WC22] WikiChip Fuse on TSMC IEDM 2022: N5/N3E SRAM ~31.8 Mib/mm^2.
[J21b] TPUv4i: 128 MB CMEM is 28% of a <400 mm^2 die -> >=1.14 MB/mm^2.
[NV]  NVIDIA H100: 1,979 dense INT8 TOPS on an 814 mm^2 die.
[G20] Abts et al., Groq TSP, ISCA 2020: 820 TOPS on 725 mm^2 (14 nm).

Only *dynamic* energy is modeled: leakage, clock tree, control and long
wires are excluded, so real chip energy would be higher.
"""

import math
from dataclasses import dataclass

from .chip import VECTOR_COST, ChipConfig, footprint
from .compiler import CostReport, MatmulOp


@dataclass(frozen=True)
class EnergyConfig:
    mac_int8_pj: float = 0.07 + 0.03      # int8 mult + int32 add [J21]
    vector_op_pj: float = (0.38 + 1.31) / 2  # avg fp32 add/mult [J21]
    sram_pj_per_byte: float = 8.5 / 8     # 32 KB bank, 64-bit read [J21]
    scratch_pj_per_byte: float = 7.5 / 8  # 8 KB bank, 64-bit read [J21]
    dram_pj_per_byte: float = 3.97 * 8    # HBM2 total [OC17]


def matmul_bytes(op: MatmulOp, unit: str, chip: ChipConfig):
    """(operand bytes, activation bytes) moved through SRAM for one op."""
    M, K, N = op.M, op.K, op.N
    if unit == "gemv":  # no reuse: every row re-reads the operand
        operand = M * K * N
        act = M * K + M * N * 4
    else:  # systolic: weights loaded once; inputs re-streamed per N tile;
        # int32 partial sums read+written once per extra K tile
        n_tiles = math.ceil(N / chip.array_cols)
        k_tiles = math.ceil(K / chip.array_rows)
        operand = K * N
        act = M * K * n_tiles + M * N * 4 * (2 * k_tiles - 1)
    return op.count * operand, op.count * act


def energy_pj(rep: CostReport, cfg: dict, chip: ChipConfig,
              e: EnergyConfig = EnergyConfig()) -> dict:
    """Dynamic energy breakdown (pJ) for a costed schedule."""
    fits = footprint(cfg)["total"] <= chip.sram_bytes
    out = {"MACs": 0.0, "weight reads": 0.0, "KV reads": 0.0,
           "activations": 0.0, "vector math": 0.0}
    for op, unit in rep.entries:
        if isinstance(op, MatmulOp):
            operand, act = matmul_bytes(op, unit, chip)
            out["MACs"] += op.count * op.M * op.K * op.N * e.mac_int8_pj
            if op.static:
                per_b = e.sram_pj_per_byte if fits else e.dram_pj_per_byte
                out["weight reads"] += operand * per_b
            else:
                out["KV reads"] += operand * e.sram_pj_per_byte
            out["activations"] += act * e.scratch_pj_per_byte
        else:
            lane_ops = VECTOR_COST[op.kind] * op.elements
            out["vector math"] += lane_ops * e.vector_op_pj
            out["activations"] += op.elements * 8 * e.scratch_pj_per_byte
    out["total"] = sum(out.values())
    return out


# SRAM: optimistic = N5 bitcell-limited density [WC22] (31.8 Mib/mm^2);
# conservative = TPUv4i product density incl. periphery [J21b].
SRAM_MM2_PER_MIB = (8 / 31.8 * 1.048576, 1.048576 / 1.14)
# Compute: whole-die TOPS/mm^2 proxies (include SRAM + I/O, so pessimistic):
# H100 at 4N [NV] and Groq TSP at 14 nm [G20].
TOPS_PER_MM2 = (1979 / 814, 820 / 725)


def area_mm2(chip: ChipConfig) -> dict:
    """(low, high) area range in mm^2 for SRAM and compute. Excludes I/O."""
    mib = chip.sram_bytes / 2**20
    tops = chip.peak_macs_per_cycle * 2 * chip.clock_hz / 1e12
    sram = tuple(mib * a for a in SRAM_MM2_PER_MIB)
    compute = tuple(tops / d for d in TOPS_PER_MM2)
    return {"SRAM": sram, "compute": compute,
            "total": (sram[0] + compute[0], sram[1] + compute[1]),
            "peak TOPS": tops}
