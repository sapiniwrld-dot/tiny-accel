# Sources for modeled and estimated numbers

Labels used in `compare.py`: **MODELED** = this project's cost model,
**MEASURED** = run on real hardware, **ESTIMATE** = derived from the
published figures below. Nothing here was measured on an NVIDIA GPU.

## NVIDIA H100 (official specs)
- SXM5: 1,979 dense INT8 TOPS, 989.5 dense FP16/BF16 TFLOPS (product pages
  list "with sparsity" figures; dense = half), 3.35 TB/s HBM3, 700 W TDP.
- PCIe: 1,513 dense INT8 TOPS, 2.0 TB/s, 350 W TDP.
- GH100 die: 814 mm², TSMC 4N, 50 MB L2 (NVIDIA Hopper architecture
  in-depth blog).
- Idle / typical batch-1 power: **not published**, so TDP is used only
  as an upper bound.

## H100 batch-1 overheads
- Kernel launch: "on an H100, we find that running on a CUDA stream incurs
  a launch cost of about 2.1 microseconds, and with CUDA graphs the launch
  cost only decreases to around 1.3 microseconds."
  Also: "an optimistic 5 us of stalling per kernel", and ~500 ns per
  global-memory load/store, two loads and two stores per dependent stage
  in a megakernel (B200 figure).
  Hazy Research, "Look Ma, No Bubbles!", 2025-05-27:
  https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
- No published per-token latency was found for a sub-10M-parameter model
  on an A100/H100. The H100 rows in `compare.py` are therefore estimates
  from kernel/stage counts × the overheads above, and are *lower bounds*
  for each software style (kernel run time is not included).

## Energy per operation (7 nm)
Jouppi et al., "Ten Lessons From Three Generations Shaped Google's TPUv4i",
ISCA 2021, Table 2 (memory is pJ per 64-bit access):

| op | pJ |
|---|---|
| int8 mult | 0.07 |
| int32 add | 0.03 |
| fp32 add / mult | 0.38 / 1.31 |
| 8 KB SRAM read | 7.5 |
| 32 KB SRAM read | 8.5 |
| 1 MB SRAM read | 14 |

45 nm reference: Horowitz, "Computing's energy problem", ISSCC 2014.

## Off-chip memory energy
- HBM2 ≈ 3.97 pJ/bit total access. O'Connor et al., "Fine-Grained DRAM",
  MICRO 2017. No HBM3 figure was found.

## Area
- SRAM, optimistic: TSMC N5/N3E ≈ 31.8 Mib/mm² (WikiChip Fuse, IEDM 2022
  coverage, an analyst estimate).
- SRAM, conservative: TPUv4i 128 MB CMEM = 28% of a <400 mm² die
  → ≥1.14 MB/mm² including periphery (Jouppi et al., ISCA 2021).
- Compute: whole-die INT8 density proxies, H100 1,979 TOPS / 814 mm²
  and Groq TSP 820 TOPS / 725 mm² at 14 nm (Abts et al., ISCA 2020).
  These include SRAM and I/O, so they overstate the compute area.
- No primary source was found for int8 MAC area at 7/5 nm.

## Measured in this project
- M2 MacBook Air, PyTorch 2.15, batch 1, 128 tokens, KV cache
  (`python -m tiny_accel.measure_gpu`), 2026-12-15:
  CPU fp32 3,068 tok/s; MPS fp32 1,507 tok/s; MPS fp16 1,514 tok/s.
- Same machine and workload, C/NEON int8, 1 thread, random weights
  (`python -m tiny_accel.cpu_baseline`), 2026-12-23: 60,235 tok/s
  (median of 5 runs; range 59,505-61,294).
