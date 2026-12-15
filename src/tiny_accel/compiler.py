"""Compiler: turn a GPT forward pass into an op schedule, then cost it.

The schedule lists every matmul and vector op in execution order. For each
matmul the compiler picks whichever unit (systolic array or GEMV engine) is
cheaper under the chip's cost model. Tests check that the matmuls in the
schedule are exactly the ones the golden model issues.
"""

from dataclasses import dataclass, field

from .chip import (ChipConfig, footprint, gemv_cycles, systolic_cycles,
                   vector_cycles)


@dataclass(frozen=True)
class MatmulOp:
    name: str
    count: int   # independent instances (e.g. one per attention head)
    M: int
    K: int
    N: int
    static: bool  # True: model weights. False: KV cache (always in SRAM)


@dataclass(frozen=True)
class VectorOp:
    name: str
    kind: str
    elements: int


def forward_schedule(cfg: dict, M: int, L: int) -> list:
    """Ops for M new tokens attending over L keys."""
    C, H, V = cfg["n_embd"], cfg["n_head"], cfg["vocab_size"]
    D = C // H
    E, Q = "elementwise", "quantize"
    ops = [VectorOp("embed", E, M * C)]
    for l in range(cfg["n_layer"]):
        p = f"L{l}."
        ops += [
            VectorOp(p + "ln1", "layernorm", M * C),
            VectorOp(p + "qkv_in", Q, M * C),
            MatmulOp(p + "qkv", 1, M, C, 3 * C, True),
            VectorOp(p + "qkv_deq", E, 3 * M * C),
            VectorOp(p + "qkv_quant", Q, 3 * M * C),  # Q rows, K/V cache
            MatmulOp(p + "qk", H, M, D, L, False),
            VectorOp(p + "score_deq", E, H * M * L),
            VectorOp(p + "softmax", "softmax", H * M * L),
            VectorOp(p + "p_scale", E, H * M * L),
            VectorOp(p + "p_quant", Q, H * M * L),
            MatmulOp(p + "pv", H, M, L, D, False),
            VectorOp(p + "pv_deq", E, M * C),
            VectorOp(p + "proj_in", Q, M * C),
            MatmulOp(p + "proj", 1, M, C, C, True),
            VectorOp(p + "proj_out", E, 2 * M * C),  # dequant + residual
            VectorOp(p + "ln2", "layernorm", M * C),
            VectorOp(p + "fc_in", Q, M * C),
            MatmulOp(p + "fc", 1, M, C, 4 * C, True),
            VectorOp(p + "fc_deq", E, 4 * M * C),
            VectorOp(p + "gelu", "gelu", 4 * M * C),
            VectorOp(p + "out_in", Q, 4 * M * C),
            MatmulOp(p + "out", 1, M, 4 * C, C, True),
            VectorOp(p + "out_deq", E, 2 * M * C),  # dequant + residual
        ]
    ops += [
        VectorOp("ln_f", "layernorm", M * C),
        VectorOp("head_in", Q, M * C),
        MatmulOp("head", 1, M, C, V, True),
        VectorOp("head_deq", E, M * V),
    ]
    return ops


def decode_schedule(cfg: dict, pos: int) -> list:
    """One generated token at position `pos` (attends to pos + 1 keys)."""
    return forward_schedule(cfg, 1, pos + 1)


def prefill_schedule(cfg: dict, T: int) -> list:
    return forward_schedule(cfg, T, T)


@dataclass
class CostReport:
    chip: ChipConfig
    weights_in_sram: bool
    cycles_by_unit: dict = field(default_factory=dict)
    macs: int = 0
    lines: list = field(default_factory=list)  # (op name, unit, cycles)
    entries: list = field(default_factory=list)  # (op, unit) for energy

    @property
    def cycles(self) -> int:
        return sum(self.cycles_by_unit.values())

    @property
    def seconds(self) -> float:
        return self.cycles / self.chip.clock_hz

    @property
    def mac_utilization(self) -> float:
        return self.macs / (self.cycles * self.chip.peak_macs_per_cycle)


def cost(schedule: list, cfg: dict, chip: ChipConfig,
         force_unit: str | None = None) -> CostReport:
    """Cycle cost of a schedule. force_unit pins every matmul to
    "systolic" or "gemv" (for what-if studies); default picks the faster.
    """
    fits = footprint(cfg)["total"] <= chip.sram_bytes
    rep = CostReport(chip=chip, weights_in_sram=fits)
    for op in schedule:
        if isinstance(op, MatmulOp):
            in_sram = fits or not op.static
            bpc = (chip.sram_bytes_per_cycle if in_sram
                   else chip.dram_bytes_per_cycle)
            options = {
                "systolic": systolic_cycles(op.M, op.K, op.N, bpc, chip),
                "gemv": gemv_cycles(op.M, op.K, op.N, bpc, chip),
            }
            unit = force_unit or min(options, key=options.get)
            cyc = op.count * (options[unit] + chip.op_overhead_cycles)
            rep.macs += op.count * op.M * op.K * op.N
        else:
            unit = "vector"
            cyc = (vector_cycles(op.kind, op.elements, chip)
                   + chip.op_overhead_cycles)
        rep.cycles_by_unit[unit] = rep.cycles_by_unit.get(unit, 0) + cyc
        rep.lines.append((op.name, unit, cyc))
        rep.entries.append((op, unit))
    return rep


def matmul_signature(schedule: list) -> list:
    """Sorted (count, M, K, N) of every matmul, for comparing with a trace."""
    return sorted((op.count, op.M, op.K, op.N)
                  for op in schedule if isinstance(op, MatmulOp))


class MatmulTrace:
    """int_matmul plug-in that records shapes and computes exactly."""

    def __init__(self):
        self.calls = []

    def int_matmul(self, a, b):
        import numpy as np

        from .golden import int8_matmul

        if b.ndim == 2:
            count, M = 1, int(np.prod(a.shape[:-1]))
        else:
            batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
            count, M = int(np.prod(batch)), a.shape[-2]
        self.calls.append((count, M, a.shape[-1], b.shape[-1]))
        return int8_matmul(a, b)
