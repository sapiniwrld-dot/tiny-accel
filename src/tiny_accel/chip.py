"""Chip configuration, memory footprint and per-unit cost models.

Every number here is a modeling assumption, not a measurement. The point is
to make each assumption explicit so the results can be checked and varied.

Units on the chip:
* systolic array  - R x C int8 MACs, weight-stationary (see systolic.py).
                    Good when many rows (tokens) share the same weights.
* GEMV engine     - `gemv_lanes` int8 MACs fed straight from SRAM, one
                    weight byte per lane per cycle. Good for one token.
* vector unit     - `vector_lanes` lanes for LayerNorm, softmax, GELU,
                    (de)quantization and residual adds.
* SRAM            - holds weights and the KV cache if they fit; otherwise
                    weights stream from DRAM (see placement()). Its bandwidth
                    is shared by operands, activations and vector data.

Simplifications (v1): units run one op at a time (no overlap between ops),
memory and compute inside an op overlap fully (cycles = max of the two),
and each op pays a fixed pipeline latency.
"""

import math
from dataclasses import dataclass

from .systolic import ArrayConfig, analytic_cycles

# Vector-unit work per element, in lane-cycles (assumed).
VECTOR_COST = {
    "elementwise": 1,  # fused dequant+bias, residual add, scaling
    "quantize": 2,     # max-reduction + scale/round
    "layernorm": 4,    # mean, variance, normalize, affine
    "softmax": 4,      # max, exp (LUT), sum, divide
    "gelu": 6,         # tanh-GELU via LUT + a few multiplies
}
VECTOR_BYTES_PER_ELEMENT = 8  # one fp32 read + one fp32 write (assumed)


@dataclass(frozen=True)
class ChipConfig:
    clock_hz: float = 1.0e9
    array_rows: int = 32
    array_cols: int = 32
    gemv_lanes: int = 1024
    gemv_latency: int = 12
    vector_lanes: int = 64
    vector_latency: int = 8
    sram_bytes: int = 8 * 2**20
    sram_bytes_per_cycle: int = 2048
    dram_bytes_per_s: float = 100e9
    op_overhead_cycles: int = 0  # control/sync cost added to every op

    @property
    def array(self) -> ArrayConfig:
        return ArrayConfig(self.array_rows, self.array_cols)

    @property
    def dram_bytes_per_cycle(self) -> float:
        return self.dram_bytes_per_s / self.clock_hz

    @property
    def peak_macs_per_cycle(self) -> int:
        return self.array_rows * self.array_cols + self.gemv_lanes


def footprint(cfg: dict) -> dict:
    """Bytes the model needs on chip (int8 weights + int8 KV cache)."""
    C, H, L = cfg["n_embd"], cfg["n_head"], cfg["n_layer"]
    V, T = cfg["vocab_size"], cfg["block_size"]
    shapes = [(C, 3 * C), (C, C), (C, 4 * C), (4 * C, C)] * L + [(C, V)]
    out = {
        "linear weights (int8)": sum(k * n for k, n in shapes),
        "scales + biases (fp32)": sum(8 * n for _, n in shapes),
        "layernorm params (fp32)": (2 * L + 1) * 2 * C * 4,
        "embeddings (fp32)": (V + T) * C * 4,
        "KV cache (int8)": L * 2 * T * C,
        "KV scales (fp32)": L * 2 * T * H * 4,
    }
    out["total"] = sum(out.values())
    return out


def placement(cfg: dict, chip: ChipConfig) -> tuple[bool, bool]:
    """(weights in SRAM, KV cache in SRAM).

    If everything fits, both are on chip. Otherwise the weights stream from
    DRAM and the KV cache keeps the SRAM, unless it is too big by itself.
    """
    fp = footprint(cfg)
    kv = fp["KV cache (int8)"] + fp["KV scales (fp32)"]
    return fp["total"] <= chip.sram_bytes, kv <= chip.sram_bytes


def matmul_bytes(M, K, N, unit: str, chip: ChipConfig) -> tuple[int, int]:
    """(operand bytes, activation bytes) moved by one M x K x N matmul."""
    if unit == "gemv":  # no reuse: every row re-reads the operand
        return M * K * N, M * K + M * N * 4
    # systolic: weights loaded once; inputs re-streamed per N tile;
    # int32 partial sums read+written once per extra K tile
    n_tiles = math.ceil(N / chip.array_cols)
    k_tiles = math.ceil(K / chip.array_rows)
    return K * N, M * K * n_tiles + M * N * 4 * (2 * k_tiles - 1)


def _matmul_memory_cycles(M, K, N, unit, operand_in_sram, chip) -> int:
    """Activations always use SRAM bandwidth; the operand shares it unless
    it streams from DRAM, in which case the two transfers overlap."""
    operand, act = matmul_bytes(M, K, N, unit, chip)
    if operand_in_sram:
        return math.ceil((operand + act) / chip.sram_bytes_per_cycle)
    return max(math.ceil(operand / chip.dram_bytes_per_cycle),
               math.ceil(act / chip.sram_bytes_per_cycle))


def systolic_cycles(M, K, N, operand_in_sram: bool, chip: ChipConfig) -> int:
    compute = analytic_cycles(M, K, N, chip.array)
    return max(compute, _matmul_memory_cycles(M, K, N, "systolic",
                                              operand_in_sram, chip))


def gemv_cycles(M, K, N, operand_in_sram: bool, chip: ChipConfig) -> int:
    compute = math.ceil(M * K * N / chip.gemv_lanes)
    memory = _matmul_memory_cycles(M, K, N, "gemv", operand_in_sram, chip)
    return max(compute, memory) + chip.gemv_latency


def vector_cycles(kind: str, elements: int, chip: ChipConfig) -> int:
    compute = math.ceil(VECTOR_COST[kind] * elements / chip.vector_lanes)
    memory = math.ceil(VECTOR_BYTES_PER_ELEMENT * elements
                       / chip.sram_bytes_per_cycle)
    return max(compute, memory) + chip.vector_latency
