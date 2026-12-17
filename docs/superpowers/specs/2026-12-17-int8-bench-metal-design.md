# int8 correctness, benchmark, Metal backend and GPT-2 matrix: audit and design

Date: 2026-12-17. Status: proposed, waiting for approval.

## Why

The owner wants to grow tiny-accel toward a GPT-2 serving study. In that study,
an upgraded TPU-v1-style chip is modeled and compared with a real M4 Mac mini.
Before the chip model grows, the int8 math needs an independent check. The
project also needs a benchmark that runs the same way on any Mac. The owner
will run it later on their M4 Mac mini.

This document covers that groundwork: the six numbered requests below. The
TPU-v1-style GPT-2 chip model (off-chip weight streaming, batching,
KV-capacity limits) is **Phase 2** and gets its own plan after this one lands.

Requests (from the owner, verbatim order):
1. Make the existing INT8 calculations correct and easy to test against an independent reference.
2. Add a benchmark that reports calculation time, throughput, and correctness on any machine.
3. Optimize the slowest parts while keeping the original simulator available for comparison.
4. If it fits, add a separate Apple Silicon implementation (Metal or a Mac AI framework), checked for compatibility, with a CPU fallback.
5. Prepare a small, real model calculation (one weight matrix from GPT-2), clearly distinguished from running the full model.
6. Document setup and commands for an M4 Mac mini, including comparison with the Mac's normal AI processing.

Rules: run what can run here; report measured results only for machines
actually tested; small reviewable steps.

## Repository audit (2026-12-17, on this machine)

Environment: Apple M2, 8 GB RAM, macOS 27.2.1, Python 3.12.16, numpy 2.5.5,
torch 2.15.0, MPS available. **This is not an M4.** The README's M2 numbers
came from this class of machine.

Test suite: 32 passed in 2.41 s.

### int8 math
- `golden.int8_matmul` is exact: it runs int8 values through float64 BLAS,
  and every partial sum stays far below 2**53. Today it is checked only
  against `systolic.matmul`, whose fast mode is another numpy int64 matmul.
  No reference is fully independent: torch integer math is not used, and no
  edge-value cases are tested (all ±127, K at the int32 bound).
- `golden.quantize` uses `np.rint`, which rounds half to even, and a float32
  scale. The result depends on the input dtype: a float64 input divides in
  float64 and can round differently from the same values in float32. Every
  current caller passes float32, but nothing enforces it. A Metal kernel has
  to reproduce this rounding exactly, so the rule must be pinned and tested.
- Values are clipped to [-127, 127], so -128 never occurs and the overflow
  guard `K * 127 * 127 < 2**31` is correct (K ≤ 133,144).

### Speed (measured here with a one-off timing script, single run each)
| Path | Shape (M×K×N) | Time |
|---|---|---:|
| `systolic.matmul` mode="cycle", 32×32 array | 64×512×512 | 0.294 s |
| `systolic.matmul` mode="fast" (int64 numpy) | 64×512×512 | 0.017 s |
| `golden.int8_matmul` (float64 BLAS) | 64×512×512 | 0.0002 s |
| `systolic.matmul` mode="cycle", 32×32 array | 1×768×3072 (one GPT-2 MLP matrix) | 1.271 s |
| golden int8 KV decode, trained tiny model | 1 token | 1.26 ms |

Slowest parts:
1. Cycle mode steps one 32×32 tile at a time in a Python loop. One GPT-2
   token would take on the order of a minute.
2. Fast mode's int64 `np.matmul` doesn't use BLAS: ~85× slower than the
   float64 path.
3. `golden.KVCache.append` concatenates on every step, which costs O(T²)
   copying. That's fine at T=128 and matters at GPT-2's 1,024. Deferred to
   Phase 2.

### Apple Silicon compatibility (tested here)
| Option | Result |
|---|---|
| `torch.mps.compile_shader` custom Metal kernel, int8×int8→int32 | works, bit-exact |
| `torch.matmul` on MPS with int32 tensors | works, bit-exact |
| `torch._int_mm` on MPS and CPU | works |
| coremltools, transformers, MLX | not installed |

Core ML computes in fp16 on the Neural Engine/GPU. As far as I know, MLX's
quantized matmul keeps activations in float. Neither can be bit-exact with
an int32-accumulating chip. They fit the "Mac's normal AI processing"
comparison, not the exact backend.

## Decisions

- **Independent reference:** a new `reference.py` with integer-only
  matmuls: numpy int64 `einsum` and, when torch is present, torch int64.
  Plus a quantize rule written as a spec: float32 in, float32 scale,
  round-half-even, clip ±127. `golden.quantize` casts its input to float32,
  which makes the rule hold for any input dtype.
- **One backend interface** for every int8 matmul implementation, so tests
  and the benchmark treat them alike.
- **Optimization:** add mode `"cycle-batched"`, the same register-level
  algorithm stepped over all tiles at once as a 3-D array. `"cycle"` stays
  untouched as the ground truth. Fast mode switches to the exact float64
  BLAS path; the int64 path lives on in `reference.py`.
- **Apple Silicon backend:** a Metal kernel through `torch.mps.compile_shader`,
  with no new dependency. CPU fallback: the numpy BLAS backend. When MPS is
  absent, the Metal backend reports "unavailable" with a reason, and the
  benchmark carries on.
- **Real matrix:** GPT-2 small (124M), layer 0 `h.0.mlp.c_fc.weight`
  (768×3072) plus its bias. Input rows: real token-embedding rows for a fixed
  list of token ids, passed through layer 0's real `ln_1`. Only the needed
  bytes are fetched with HTTP Range requests from Hugging Face
  `openai-community/gpt2` `model.safetensors`, pinned to a commit. The parser
  is ~30 lines of stdlib + numpy, with no dependency. Every output is labeled
  "one matrix of layer 0, not the full model".
  *Claude's call:* I believe `sshleifer/tiny-gpt2` has random weights, so I
  used GPT-2 small for real trained weights.
- **Benchmark:** `python -m tiny_accel.bench`. Prints a table and writes JSON
  with machine info, per backend × case: median/min time, GOP/s,
  bit-exact vs reference, and max |diff|. Results go to
  `results/<chip>-<timestamp>.json`. Only machines actually run get a file.
- **Core ML comparison:** an optional `mac` dependency group. It gets a
  single-linear-layer Core ML model on the same GPT-2 matrix, run through
  `compute_units=ALL`. It reports time and max relative error vs float. It
  is never called bit-exact. It's done only if coremltools installs on
  Python 3.12 here; otherwise it's documented as untested.
- **M4 guide:** `docs/m4-mac-mini.md` with exact commands. It is left without
  M4 numbers until the owner runs it.

## Non-goals (this phase)
Full GPT-2 inference, GPT-2 tokenizer, batching/TPU-v1 chip model (Phase 2),
RTL, changing any published README numbers.

## Anti-goals
- Any number in docs labeled measured that wasn't measured on that machine.
- A faster path that silently differs from `"cycle"` mode in output or cycles.
- Tests needing network access to pass.
