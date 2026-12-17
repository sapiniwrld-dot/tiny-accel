# Benchmark tiny-accel on an M4 Mac mini

This guide runs the int8 benchmark, the real GPT-2 matrix demo, the optional
Core ML comparison and the batch-1 decode measurement on your own Mac. It
then shows how to compare your results with the M2 results committed in
`results/`.

**No M4 numbers are in this repo until someone runs this.** Every number in
the README and in `results/` was measured on an Apple M2 (8 GB) and is
labelled that way.

## 1. Prerequisites

- macOS on Apple Silicon.
- Xcode Command Line Tools, for `git`. The `metal` backend does not need
  them: PyTorch compiles its kernels at run time through macOS itself.

  ```bash
  xcode-select --install
  ```

- [uv](https://docs.astral.sh/uv/getting-started/installation/):

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

uv installs Python 3.12 for the project when it needs to.

## 2. Get the code and install

```bash
git clone <this repository's URL> tiny-accel
cd tiny-accel
uv sync                 # numpy, torch, pytest
uv sync --group mac     # optional: adds coremltools for the Core ML row
```

## 3. Data and checkpoint

The decode row and `measure_gpu` need the trained tiny GPT. Train it once
(about 7 minutes on an M2 GPU; likely faster on an M4):

```bash
mkdir -p data
curl -L -o data/tinyshakespeare.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
uv run python -m tiny_accel.train        # writes checkpoints/model.pt
```

Without a checkpoint the benchmark still runs. It prints
`tiny-gpt decode: skipped (no checkpoint)`.

## 4. Run

Run these top to bottom:

```bash
# Tests: every backend is checked bit for bit against an integer reference.
uv run pytest -q

# int8 matmul benchmark. quick = 5 shapes (seconds); full = 7 shapes (about a minute).
uv run python -m tiny_accel.bench --suite quick
uv run python -m tiny_accel.bench --suite full --fetch

# One real GPT-2 small matrix (layer 0 mlp.c_fc). First run downloads about
# 9.5 MB from Hugging Face (pinned commit) into data/gpt2/.
uv run python -m tiny_accel.gpt2_matrix

# Optional: add a Core ML (fp16) row on the real GPT-2 matrix.
uv run --group mac python -m tiny_accel.bench --suite full --coreml

# Batch-1 decode of the tiny GPT with PyTorch, on the GPU and on the CPU.
uv run python -m tiny_accel.measure_gpu --device mps
uv run python -m tiny_accel.measure_gpu --device cpu
```

To compare with the committed M2 file, use the `bench --suite full` run
that includes the GPT-2 case: the one with `--fetch` or `--coreml`.
`--fetch` downloads the GPT-2 matrix when it is not cached yet. Once it is
cached, later runs include the GPT-2 case on their own.

`--coreml` takes a compute-unit name: `ALL` (default), `CPU_ONLY`,
`CPU_AND_GPU` or `CPU_AND_NE`.

`--backends numpy-blas,metal,auto` limits the run to some backends. Leave
it out to run all of them.

On the M2, coremltools 9.0 printed `Torch version 2.15.0 has not been tested
with coremltools`. The conversion still worked. Ignore that warning unless
the Core ML row fails.

## 5. Read the results

Each `bench` run prints a table and writes one JSON file to `results/`,
named after the chip and the time, for example
`results/apple-m4-20270105-101500.json`. A run never overwrites an earlier
file.

The JSON holds:

- `kind`: always `"MEASURED"`.
- `machine`: chip, memory, macOS version (`os`), Python, numpy and torch
  versions, and whether MPS is available.
- `rows`: one per (case, backend):
  - `e2e_median_s`: **full cost**. int8 numpy arrays in, int32 numpy array
    out, every call. This includes conversions, uploads to the GPU, the
    wait for the GPU and the download. Nothing is cached between calls.
  - `compute_median_s`: compute only. The inputs are already converted and
    resident (on the GPU for `metal`). The wait for the GPU is included.
  - `gops_e2e`, `gops_compute`: 2·M·K·N operations per second, in billions.
  - `exact`: `true` when the int32 result equals the integer reference bit
    for bit.
  - `skipped_reason`: why a row was not run. For example, the
    cycle-level simulator skips large shapes. `error: …` means that backend
    failed on that case; the other rows still ran.
- `decode`: tokens per second of the int8 KV-cache decode of the tiny GPT
  (median of `runs` timed runs after one warm-up), and whether it is
  bit-exact against a decode that uses the integer reference.

**exact vs "n/a (fp16)".** Every int8 backend must produce exactly the same
int32 accumulators as the integer reference. `exact: yes` means it did, and
`NO` would be a bug. The Core ML row computes in float16, so it cannot be
bit-exact and shows `n/a (fp16)`. Instead, its JSON row has
`max_rel_err_vs_float`: max |Core ML − float| / max |float|.

**The Core ML row is not a full-cost row.** Core ML compiles the weights
into the model, so each call only sends `x` in and gets `y` out. Compare it
with the int8 *compute-only* column, not with int8 full cost, which sends
the weights on every call.

**`auto`** times `metal` and `numpy-blas` once per shape, then uses the
faster one. When Metal loses (small decode shapes), `auto` uses the CPU.

## 6. Compare with the M2

This prints the M2 and M4 full-cost times side by side, by case and
backend. Replace the two paths with your files:

```bash
uv run python - results/apple-m2-20261217-134740.json results/<your-file>.json <<'EOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
print(a["machine"]["chip"], "vs", b["machine"]["chip"])
key = lambda r: (r["case"], r["backend"])
other = {key(r): r for r in b["rows"]}
for r in a["rows"]:
    s = other.get(key(r))
    if not s or r["e2e_median_s"] is None or s["e2e_median_s"] is None:
        continue
    print(f"{r['case'][:38]:<38} {r['backend']:<22} "
          f"{r['e2e_median_s']*1e3:9.3f} ms {s['e2e_median_s']*1e3:9.3f} ms "
          f"x{r['e2e_median_s']/s['e2e_median_s']:.2f}  exact {s['exact']}")
EOF
```

`x2.00` means the second machine took half the time. Compare runs of the
same suite. Metal's full-cost time varies up to about 2x between runs on
mid-size shapes (seen on the M2), so run the bench two or three times and
compare the typical value, not one run. The real GPT-2 row only appears in runs that had the matrix
cached or used `--fetch`.

`measure_gpu` prints tokens per second and does not write a file. Write
the numbers down next to the M2 values in the README's headline table.
