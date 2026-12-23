# tiny-accel

**A simulated int8 ML accelerator, built from the ground up for one job: batch-1 decoding of a tiny character-level GPT.**

tiny-accel trains a small GPT (826,433 parameters) on Tiny Shakespeare. It then
quantizes the model to int8 and checks the result against a numpy golden model.
A cycle-level systolic-array simulator, a compiler, and a cost model of a small
chip run the same model. The modeled chip has a 32×32 systolic array, a
1,024-lane GEMV engine, a 64-lane vector unit and 8 MiB of on-chip SRAM. The
modeled chip's latency is compared with batch-1 decode measured on an Apple M2
(PyTorch, and an optimized C/NEON int8 decoder) and with lower-bound H100 latency estimates built from published launch and
sync overheads. On this deliberately narrow workload the model puts the chip at
**~2.7 µs/token**. See the caveats directly below before reading the numbers.

### Headline results: batch-1 decode, 128 tokens, KV cache

| System | Kind | µs/token | tokens/s | Modeled chip is |
|---|---|---:|---:|---:|
| tiny-accel chip (this project) | **MODELED** | 2.7 | 372,439 | 1.0× |
| M2 CPU, C/NEON int8, 1 thread | **MEASURED** | 16.6 | 60,235 | 6.2× faster |
| H100, fused megakernel, 21 stages (launch/sync only) | **ESTIMATE** | 42.0 | 23,810 | 15.6× faster |
| H100, 54 kernels, CUDA Graphs (launch only) | **ESTIMATE** | 70.2 | 14,245 | 26.1× faster |
| M2 CPU, PyTorch eager, fp32 | **MEASURED** | 325.9 | 3,068 | 121.4× faster |
| M2 GPU (MPS), PyTorch eager, fp32 | **MEASURED** | 663.6 | 1,507 | 247.1× faster |

H100 rows are **lower bounds on latency** for each software style. They count
only launch/sync overhead, not kernel run time, so a real H100 would be slower
than these rows, not faster. The chip row comes from a cost model, not from
silicon.

---

> ## ⚠️ What this is and isn't
>
> - **It is a simulation and cost model, not silicon.** There is no RTL, FPGA or
>   tape-out yet. The chip numbers come from the explicit modeling assumptions
>   in `chip.py` and `energy.py`.
> - **No NVIDIA GPU was used.** The H100 rows are **ESTIMATES**: kernel/stage
>   counts multiplied by published per-kernel launch/sync overheads
>   ([Hazy Research, 2025](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)).
>   They are lower bounds on latency and leave out kernel run time.
> - **Energy is dynamic energy only**, using 7 nm per-operation constants
>   (Jouppi et al., ISCA 2021) and 32 KB SRAM banks; 1 MB banks would raise it
>   by about half. Leakage, the clock tree, control logic and long
>   wires are excluded, so real energy would be higher.
> - **Area is a wide range** (3.7–11.0 mm²). It comes from public SRAM-density
>   and whole-die TOPS/mm² proxies. No primary source for int8 MAC area was
>   found.
> - **The workload is deliberately narrow.** It is batch-1 decode of an
>   826k-parameter model whose whole footprint (1.04 MiB) fits in 8 MiB of SRAM.
>   The speedup comes from never leaving on-chip memory and never paying a
>   kernel launch. **It does not generalize** to large models that need off-chip
>   memory, or to large batches, where GPUs are built to excel.
> - **Most of the gap to PyTorch is software overhead.** The same M2 CPU runs
>   this model about 20× faster in hand-written C/NEON int8 than in PyTorch
>   eager. Against that baseline the modeled chip is ~6× faster, not 121×.
> - The only measured hardware here is an M2 MacBook Air.

---

## Architecture

```
                 ┌──────────────────────────────────────────────────────────┐
  ┌────────┐     │                     tiny-accel (modeled)   1 GHz         │
  │  Host  │────►│                                                          │
  │ (CPU)  │ ops │   ┌──────────────────────────────────────────────────┐   │
  └────────┘     │   │      On-chip SRAM  8 MiB   (2,048 B/cycle)       │   │
      ▲          │   │  int8 weights · fp32 scales/LN/emb · int8 KV     │   │
      │          │   └───────┬───────────────────┬──────────────────┬───┘   │
      │ tokens   │           │                   │                  │       │
      │          │   ┌───────▼───────┐   ┌───────▼───────┐   ┌──────▼─────┐ │
      └──────────│   │ Systolic array│   │  GEMV engine  │   │ Vector unit│ │
                 │   │  32×32 int8   │   │ 1,024 int8    │   │  64 lanes  │ │
                 │   │ weight-       │   │ lanes, weights│   │ LN, softmax│ │
                 │   │ stationary    │   │ streamed from │   │ GELU, quant│ │
                 │   │ (prefill)     │   │ SRAM (decode) │   │ residuals  │ │
                 │   └───────────────┘   └───────────────┘   └────────────┘ │
                 │                                                          │
                 │   DRAM fallback 100 GB/s (unused: everything fits)       │
                 └──────────────────────────────────────────────────────────┘
```

| Unit | Modeled config | Role |
|---|---|---|
| Systolic array | 32×32 int8 MACs, weight-stationary | Matmuls where many rows (tokens) share the same weights, i.e. prefill |
| GEMV engine | 1,024 int8 lanes, one weight byte per lane per cycle, straight from SRAM | One-token matmuls (decode) |
| Vector unit | 64 lanes | LayerNorm, softmax, GELU, (de)quantization, residual adds |
| SRAM | 8 MiB, 2,048 B/cycle | Holds all weights and the KV cache (footprint 1.04 MiB) |
| Peak | 2,048 int8 MACs/cycle at 1 GHz (≈4.1 TOPS) | |

The **compiler** (`compiler.py`) turns a GPT forward pass into an op schedule.
For each matmul it picks whichever unit is cheaper under the cost model. In v1,
units run one op at a time with no overlap between ops. Inside an op, memory
and compute overlap fully, and each op pays a fixed pipeline latency. Weights,
KV reads, activations and vector data all share the SRAM bandwidth.

### Why a weight-stationary array wastes batch-1 decode

A weight-stationary systolic array loads a tile of weights and reuses it for
every row (token) streamed through. In prefill there are 128 rows to reuse the
weights on. In decode there is only one, so the array spends almost all of its
time loading weights and filling/draining the pipeline (`bench_array`,
925,824 int8 MACs per token):

| Array | Prefill (M=128) cycles/tok | Prefill util | Decode (M=1) cycles/tok | Decode util |
|---|---:|---:|---:|---:|
| 8×8 | 16,969 | 85.25% | 333,040 | 4.34% |
| 16×16 | 4,926 | 73.41% | 170,328 | 2.12% |
| **32×32** | **1,575** | **57.41%** | **86,260** | **1.05%** |
| 64×64 | 646 | 34.99% | 49,660 | 0.46% |
| 128×128 | 323 | 17.51% | 31,023 | 0.18% |

A bigger array makes decode utilization *worse*.

**The fix:** in decode, every weight is used exactly once per token. The
bottleneck is weight bandwidth, not MAC count. The GEMV engine reads one weight
byte per lane per cycle directly from SRAM, and the whole model lives in SRAM,
so there is no DRAM traffic and no weight-load phase. With this design, one
decode token at position 127 takes 2,853 cycles (2.85 µs): 52.3% GEMV, 47.7%
vector. MAC utilization of peak is 15.8%.

---

## Correctness

Each layer is checked against the one below it:

| Check | Result |
|---|---|
| PyTorch vs numpy float golden model | max \|logit diff\| 1.28e-05; val loss 1.5002 for both |
| float vs int8 golden model (40,960 val tokens) | val loss **1.5002 → 1.5008** (+0.0005); top-1 agreement **98.49%** |
| Cycle-level systolic simulator vs golden int8 matmul | **Bit-exact**, including a full GPT forward pass on the array (`test_full_gpt_forward_on_array_is_bit_exact`) |
| Simulator "cycle" mode vs closed-form "fast" mode | Identical results and cycle counts |
| int8 KV-cache decode vs full recompute (128 tokens) | max \|logit diff\| **0.00e+00**, top-1 agreement 100.00% |
| Compiler schedule vs matmuls the golden model actually issues | `True` (decode and prefill; MAC count matches) |
| Native C/NEON int8 decoder vs int8 golden model (random weights) | Same scheme, not bit-exact: rounding flips move logits by up to ~1.5% of the largest logit |
| Test suite | **75 passed** (`uv run --group qwen-test pytest -q`; 46 without the Qwen tests) |

The int8 model still writes plausible pseudo-Shakespeare (from `evaluate`):

```
RICHARD:
I will not sorry that you can sleep.

GLOUCESTER:
Ay, then I do fair of lose that the oracle.
```

---

## Quantization scheme

All quantization is symmetric, with int8 values in [-127, 127]. Every matmul is
int8 × int8 → int32, and scales are applied afterwards.

- **Weights:** one scale per output channel, fixed at load time.
- **Activations:** one scale per row (per token), computed on the fly.
- **Attention:** Q is scaled per row and K per token. For `P @ V`, V gets one
  scale per token, and that scale is **folded into the probabilities** before
  they are quantized: `P @ V == (P * s_v) @ (V / s_v)`.
- **Consequence:** every K and V scale depends only on its own token, so the
  **int8 KV cache never needs requantizing** as new tokens arrive.
- LayerNorm, softmax, GELU and residual adds stay in float (vector unit).

---

## Results

All chip numbers are **MODELED** at 1 GHz with `op_overhead_cycles = 0` unless
stated otherwise.

### Latency

| System | Kind | µs/tok | tok/s | Modeled chip is |
|---|---|---:|---:|---:|
| modeled chip (this project) | MODELED | 2.7 | 372,439 | 1.0× |
| M2 CPU, C/NEON int8, 1 thread | MEASURED | 16.6 | 60,235 | 6.2× |
| M2 CPU, PyTorch eager | MEASURED | 325.9 | 3,068 | 121.4× |
| M2 GPU (MPS), PyTorch eager | MEASURED | 663.6 | 1,507 | 247.1× |
| H100, 54 kernels, no graphs (launch only) | ESTIMATE | 113.4 | 8,818 | 42.2× |
| H100, 54 kernels, CUDA Graphs (launch only) | ESTIMATE | 70.2 | 14,245 | 26.1× |
| H100, 54 kernels at 5 µs stall each | ESTIMATE | 270.0 | 3,704 | 100.6× |
| H100, fused megakernel, 21 stages | ESTIMATE | 42.0 | 23,810 | 15.6× |

- Chip: 2.69 µs/token averaged over 128 decode positions (343.7 µs for 128
  tokens). A single token at position 127 takes 2.85 µs (350,508 tok/s).
  Prefill of 128 tokens takes 217.12 µs (589,541 tok/s).
- H100 estimates: 54 kernels per token assumes one kernel per compute op in the
  PyTorch decoder in `measure_gpu.py`. The op count is tested against a CPU
  trace; it has not been checked on CUDA. Each kernel is charged 2.1 µs (stream), 1.3 µs (CUDA
  Graphs) or an "optimistic 5 µs" stall. The megakernel row assumes 21
  dependent stages at ~2 µs each (2 loads + 2 stores at ~500 ns; that
  per-access figure was published for B200).
- M2 native: `cpu_decoder.c`, a single-thread int8 KV-cache decoder using Arm
  SDOT, with the golden model's quantization scheme. Median of 5 runs, each the
  median of 2,000 decodes of 128 tokens, on battery power. The checkpoint was
  not available, so it ran with random weights of the same shapes; the decoder
  does the same work for any weights. It is optimized but not proven optimal:
  Apple's matrix coprocessor and multiple threads were not tried.
- M2 PyTorch: an M2 MacBook Air with PyTorch 2.15, batch 1, 128 tokens, KV cache;
  CPU is the median of 3 runs, MPS the median of 10. MPS fp16 gave 1,514 tok/s (660.4 µs), essentially
  the same as fp32: at this size, launch overhead dominates, not arithmetic.

### Energy (dynamic only)

**1.21 µJ/token → 0.45 W while generating.** Breakdown at position 127:

| Component | µJ | Share |
|---|---:|---:|
| MACs | 0.093 | 7.0% |
| **Weight reads (SRAM)** | **0.844** | **63.8%** |
| KV reads | 0.139 | 10.5% |
| Activations | 0.205 | 15.5% |
| Vector math | 0.042 | 3.2% |

Moving weights costs about 9× more than multiplying them. This is the classic
result that data movement, not arithmetic, dominates inference energy.

These numbers assume the 8 MiB of SRAM is built from 32 KB banks. Larger banks
cost more per read, and that one assumption moves the total by about half:

| SRAM bank | pJ per 64-bit read | Decode µJ/token | Decode W | Prefill, GEMV only | Prefill, array only |
|---|---:|---:|---:|---:|---:|
| **32 KB (default)** | 8.5 | **1.21** | 0.45 | 169.47 µJ | 68.10 µJ |
| 1 MB | 14.0 | 1.80 | 0.67 | 250.94 µJ | 68.74 µJ |

With 1 MB banks the systolic array's prefill energy advantage grows from ~2.5×
to ~3.7×, because it reads each weight only once. Neither row includes the wires
that connect the banks.

For scale only: 700 W TDP × 42 µs gives 29,400 µJ per token for the H100
megakernel case. This is not a bound in either direction: TDP overstates power,
while 42 µs is a lower bound on latency. It is not a measurement, and it is not an apples-to-apples comparison with a dynamic-only
model. Batch-1 power for H100 is not published.

### Area

**3.7–11.0 mm²** in total: SRAM 2.0–7.4 mm², compute 1.7–3.6 mm², peak 4.1
TOPS. The low end uses an analyst estimate of TSMC N5/N3E SRAM density
(≈31.8 Mib/mm²). The high end uses TPUv4i's CMEM including periphery
(≥1.14 MB/mm²). Compute area uses whole-die TOPS/mm² proxies (H100, Groq TSP)
that include SRAM and I/O, so they overstate it.

### Sensitivity to control/sync overhead

The base model charges zero cycles per op for control. Real hardware won't be
that clean, so here is a fixed per-op penalty compared against the *fastest*
H100 estimate (megakernel, 42.0 µs) and the measured native M2 CPU decoder
(16.6 µs):

| Overhead | µs/token | tok/s | Fastest H100 estimate is | Native M2 CPU is |
|---|---:|---:|---:|---:|
| +0 cycles/op | 2.69 | 372,439 | 15.6× slower | 6.2× slower |
| +10 | 3.89 | 256,739 | 10.8× slower | 4.3× slower |
| +25 | 5.71 | 175,131 | 7.4× slower | 2.9× slower |
| +50 | 8.73 | 114,482 | 4.8× slower | 1.9× slower |
| +100 | 14.79 | 67,636 | **2.8× slower** | **1.1× slower** |

At +100 cycles per op the chip still beats the fastest H100 estimate by more than
2×, but it only about ties one M2 CPU core. Low control overhead is therefore
essential to the design. Remember that the H100 rows are themselves lower bounds
that exclude kernel run time.

### Design sweep: what to spend area on

Decode throughput (tok/s) by GEMV lanes × vector lanes. Energy is 1.21 µJ/token
in every configuration.

| GEMV \ vector | 32 | 64 | 128 | 256 | Area mm² |
|---|---:|---:|---:|---:|---|
| 256 | 170,648 | 192,123 | 205,044 | 211,954 | 3.1–9.6 |
| 512 | 239,234 | 283,688 | 312,793 | 329,164 | 3.3–10.1 |
| **1024** | 299,401 | **372,439** | 424,268 | 454,959 | 3.7–11.0 |
| 2048 | 339,587 | 436,729 | 509,749 | 554,708 | 4.5–12.8 |

**Vector lanes are the cheapest lever.** From the default (1024 / 64), going
to 128 vector lanes gives +14% tok/s. The area model does not count the
vector unit, so its cost isn't shown; 64 extra lanes are small next to
8 MiB of SRAM, but not free. Doubling GEMV lanes to 2048 gives +17% but raises area to 4.5–12.8 mm².
This matches the decode breakdown: once matmuls are fast, LayerNorm, softmax and
GELU make up nearly half the cycles.

### Keep the systolic array?

Prefill of 128 tokens:

| Mode | Latency | Energy |
|---|---:|---:|
| auto (fastest unit) | 217.1 µs | 169.47 µJ |
| GEMV engine only | 217.1 µs | 169.47 µJ |
| systolic array only | 302.4 µs | 68.10 µJ |
| auto, SRAM bandwidth cut to 256 B/cycle | 323.2 µs | 68.10 µJ |

The array uses **~2.5× less energy** for prefill, because it reuses each
weight across 128 tokens instead of re-reading it from SRAM. It is also **~39%
slower**. With the default 2,048 B/cycle of SRAM bandwidth, the latency-first
compiler never chooses it. It becomes the fastest choice only when SRAM
bandwidth is scarce. For this model it is an energy option for prefill, not a
latency win. It also stays in the design as the datapath whose bit-exactness
was verified cycle by cycle.

---

## Running a real model: Qwen3.5 4B on the C decoder

`qwen_decoder.c` runs the text part of Qwen3.5 4B on the Mac's CPU with the
same idea as the tiny GPT decoder: int8 matmuls on Arm SDOT. This is real
execution, not the modeled chip. It reads the weights that Ollama has already
downloaded, but does not use Ollama to run them.

- **Weights:** 4-bit NVFP4. Every value doubled is a small integer, so the
  weights expand to int8 without loss. The output head is rounded to int8.
- **Activations:** int8, one scale per 16 values. **KV cache:** fp16.
- **Checked against Hugging Face:** on tiny random models the logits match the
  reference implementation to float precision once the same rounding is applied
  to the reference (`tests/test_qwen.py`).
- **Checked against Ollama:** on two prompts it picked Ollama's next token
  116 times out of 120; the other 4 were its second choice.

Generation speed on an 8 GB M2, 2026-12-23: **4.6 to 16.2 tok/s**, against
19.1 to 20.8 tok/s for Ollama on the GPU. The Mac was swapping, which probably
explains the wide range.

The 4-bit weights are used in place from the memory-mapped model files, so the
decoder's private memory is **0.95 GB** (it was 3.08 GB with a repacked copy),
and logits are bit-identical to that version. The other ~2 GB is file cache,
which macOS can drop without swapping but must reread from disk when needed. On
a full 8 GB Mac that can make answers many times slower; see
[`docs/qwen-server.md`](docs/qwen-server.md). In
paired runs, generation went from 3.5 and 15.6 tok/s to 14.7 and 14.2 tok/s.

Prompts are read in batches of up to 32 tokens, so each weight is fetched and
expanded once per batch: **77 to 99 tok/s**, or 10.4 s for a 1,024-token prompt.
That is about 6× faster than one token at a time in the same run (16.4 tok/s).
Ollama reached 133 tok/s on a 25-token prompt. Batched and single-token results
are bit-identical.

```bash
ollama pull qwen3.5:4b
uv run --group qwen python -m tiny_accel.qwen "What is a systolic array?"
uv run --group qwen-test pytest -q tests/test_qwen.py tests/test_qwen_server.py
```

Text only, macOS on Apple Silicon only. The command above decodes greedily.

### Chat server

`qwen_server.py` puts an OpenAI-compatible API in front of the decoder, so
existing clients can use it:

```bash
uv run --group qwen python -m tiny_accel.qwen_server
# then point a client at http://127.0.0.1:11435/v1, model "qwen3.5:4b"
```

It serves `/v1/models` and `/v1/chat/completions`, plain or streaming, with
temperature, top_p, presence_penalty, max_tokens, stop and seed. Tools, images
and thinking are refused with a clear error. Requests run one at a time. There
is no password, so it only listens on this machine unless `--host` is given.
The first answer after loading is slower, because the weights are still being
read from disk: 5.6 s against 2.1 s for the same question again. Setup, starting
it at login and connecting a client: [`docs/qwen-server.md`](docs/qwen-server.md).

---

## Reproduce

Tested on Apple Silicon (M2, PyTorch MPS backend). Needs
[uv](https://docs.astral.sh/uv/) and Python ≥ 3.12.

```bash
# 1. Environment
uv sync

# 2. Data: Tiny Shakespeare
mkdir -p data
curl -L -o data/tinyshakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

# 3. Train the float GPT (5,000 iters; ~417 s on the M2 GPU; writes checkpoints/model.pt)
uv run python -m tiny_accel.train

# 4. Float vs int8 accuracy, golden-model checks, samples
uv run python -m tiny_accel.evaluate

# 5. Systolic-array utilization sweep (prefill vs decode)
uv run python -m tiny_accel.bench_array

# 6. Chip cost model, footprint, KV-cache decode check
uv run python -m tiny_accel.chip_report

# 7. Measure real batch-1 decode on this machine
uv run python -m tiny_accel.measure_gpu --device mps
uv run python -m tiny_accel.measure_gpu --device cpu
#    optional: --dtype float16
#    Optimized C/NEON int8 decoder (Arm only, needs a C compiler)
uv run python -m tiny_accel.cpu_baseline

# 8. Modeled vs measured vs estimated comparison, energy, area, sweeps
uv run python -m tiny_accel.compare

# 9. Tests
uv run pytest -q
```

Notes:
- `train` picks `mps` when it is available and falls back to `cpu` otherwise.
- `measure_gpu.py` also runs on CUDA (`--device cuda`, e.g. on a cloud GPU).
  That is the planned route to replacing the H100 estimates with a
  measurement.
- `compare.py` uses the M2 tok/s values recorded in this README (constants at
  the top of the file). If you measure on different hardware, update them.

---

## Limitations & future work

- **RTL.** Write the systolic array and GEMV engine in Verilog/SystemVerilog,
  then cross-check them cycle by cycle against the Python simulator and the
  golden model.
- **FPGA.** Run the RTL on an FPGA to get real cycle counts and power for at
  least the array.
- **Real H100 measurement.** Run `measure_gpu.py --device cuda` (and a
  CUDA Graphs variant) to replace the ESTIMATE rows with MEASURED ones.
- **Static power.** Add leakage, clock tree and control energy. Today's
  energy is dynamic-only.
- **Overlap between units.** v1 runs one op at a time. Pipelining the GEMV
  engine and vector unit could hide part of the 47.7% of decode time spent
  in the vector unit.
- **Larger models.** Shard bigger models across multiple chips, with an
  inter-chip interconnect cost model. This is where the "fits in SRAM"
  assumption breaks and the real engineering starts.
- **Batch > 1.** Model the regime where the systolic array and GPUs earn
  their keep.

---

## Sources

Full citations, quotes and links are in [`docs/sources.md`](docs/sources.md).
Key ones:

- **H100 launch/sync overheads:** Hazy Research, "Look Ma, No Bubbles!",
  2025-05-27. Cited figures: ~2.1 µs launch on a CUDA stream, ~1.3 µs with CUDA
  Graphs, "an optimistic 5 us of stalling per kernel", and ~500 ns per
  global-memory access in a megakernel (B200 figure).
  <https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>
- **H100 specs (NVIDIA):** SXM5 1,979 dense INT8 TOPS, 3.35 TB/s HBM3, 700 W
  TDP; GH100 die 814 mm².
- **7 nm energy per op:** Jouppi et al., "Ten Lessons From Three Generations
  Shaped Google's TPUv4i", ISCA 2021, Table 2 (e.g. int8 mult 0.07 pJ; 1 MB
  SRAM read 14 pJ per 64-bit access). 45 nm reference: Horowitz, ISSCC 2014.
- **HBM2 energy:** O'Connor et al., "Fine-Grained DRAM", MICRO 2017
  (≈3.97 pJ/bit).
- **SRAM density:** WikiChip Fuse coverage of TSMC at IEDM 2022 (≈31.8
  Mib/mm², analyst estimate). TPUv4i CMEM (Jouppi et al., 2021).
- **Compute density proxy:** Abts et al., Groq TSP, ISCA 2020 (820 TOPS on
  725 mm², 14 nm).
- **Dataset:** Tiny Shakespeare, from Andrej Karpathy's `char-rnn` repository.

No published per-token latency was found for a sub-10M-parameter model on an
A100/H100, which is why the H100 rows are derived estimates.

## License

MIT. See [`LICENSE`](LICENSE).

*NVIDIA and H100 are trademarks of NVIDIA Corporation. This project is not
affiliated with or endorsed by NVIDIA or Apple.*
