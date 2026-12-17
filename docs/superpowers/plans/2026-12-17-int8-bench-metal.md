# int8 Reference, Benchmark, Metal Backend and GPT-2 Matrix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Pin the int8 math to an independent reference. Add a portable benchmark, a faster cycle-level simulator mode, an exact Metal backend with CPU fallback, a real GPT-2 weight-matrix demo and an M4 Mac mini guide.

**Architecture:** Every int8 matmul implementation sits behind one `Backend` interface in `backends.py`. Tests and `bench.py` loop over the registry, comparing each backend with `reference.py`. The GPT-2 matrix arrives through a small Range-request safetensors reader and becomes one more benchmark case.

**Tech Stack:** Python 3.12, numpy, torch (MPS + `torch.mps.compile_shader`), pytest, uv. Optional: coremltools (group `mac`).

**Spec:** `docs/superpowers/specs/2026-12-17-int8-bench-metal-design.md`

## Global Constraints

- No new required runtime dependencies: only `numpy` and `torch`. Optional extras go in a `mac` dependency group.
- `uv run pytest -q` passes offline. Network tests are marked `@pytest.mark.network` and skipped unless `TINY_ACCEL_NETWORK=1`.
- `systolic.run_tile` and mode `"cycle"` stay byte-for-byte unchanged.
- Quantize rule: float32 input, scale = amax/127 as float32 (1.0 when amax is 0), `np.rint` (half-to-even), clip to [-127, 127].
- Measured numbers appear only for machines actually run, and every result records machine info. Modeled/estimated numbers keep their labels.
- GPT-2 source: `https://huggingface.co/openai-community/gpt2/resolve/<commit>/model.safetensors`. `<commit>` is pinned in code: the `X-Repo-Commit` header value at implementation time.

## Review Focus

- No MPS (Intel Mac, Linux, CI): the Metal backend reports unavailable and the bench still completes on CPU. Tests in Tasks 4 and 5.
- No network or HF error during the GPT-2 fetch: a clear one-line message, and the bench skips that case instead of crashing. Tests in Tasks 6 and 3.
- Shapes that aren't multiples of the tile or threadgroup size (N=50257, K=1, M=1), and K right at the int32 bound: every backend is still bit-exact. Tests in Tasks 1, 4 and 5.
- Checkpoint missing on a fresh clone (`checkpoints/` is gitignored): the bench skips the trained-model decode case. Test in Task 3.
- Running the bench twice doesn't overwrite earlier results, because file names carry a timestamp. Test in Task 3.

---

### Task 1: Independent int8 reference + pinned quantize rule

**Files:**
- Create: `src/tiny_accel/reference.py`
- Modify: `src/tiny_accel/golden.py` (`quantize`: cast input to float32)
- Test: `tests/test_reference.py`

**Interfaces:**
- Produces: `ref_matmul_int64(a: np.ndarray, b: np.ndarray) -> np.ndarray` (int8 in, int32 out, via int64 `einsum`, broadcasting like `np.matmul`); `ref_matmul_torch(a, b) -> np.ndarray` (torch int64 on CPU); `ref_quantize(x, axis) -> (np.int8 array, np.float32 scale)`, an independent implementation of the pinned rule using `np.round` on float32; `K_MAX = 133_144`.

- [ ] **Step 1: Write failing tests** `test_golden_matches_int64_reference` (random shapes incl. (1,1,1), (3,7,50257), batched (4,2,5,9)@(4,2,9,3)); `test_edge_values_exact` (all +127 × all −127 at K=K_MAX: result == −127·127·K_MAX); `test_overflow_guard_trips_above_k_max` (K_MAX+1 raises AssertionError); `test_torch_reference_agrees`; `test_quantize_matches_reference_float32`; `test_quantize_dtype_independent` (float64 input gives the same q and scale as the float32 cast); `test_quantize_half_to_even` (x=[0.5,1.5,2.5,127] with amax 127 → q=[0,2,2,127]); `test_quantize_zero_row` (scale 1.0, q 0).
- [ ] **Step 2:** `uv run pytest tests/test_reference.py -q`. Expected: FAIL (`ModuleNotFoundError: tiny_accel.reference`).
- [ ] **Step 3:** Implement `reference.py`. In `golden.quantize`, add `x = np.asarray(x, np.float32)` first.
- [ ] **Step 4:** `uv run pytest -q`. Expected: all pass (32 old + new).
- [ ] **Step 5:** Commit: `test: independent int8 reference and pinned quantize rule`.

### Task 2: Backend interface

**Files:**
- Create: `src/tiny_accel/backends.py`
- Test: `tests/test_backends.py`

**Interfaces:**
- Consumes: `reference.ref_matmul_int64`, `golden.int8_matmul`, `systolic.matmul`.
- Produces:
  ```python
  @dataclass
  class Backend:
      name: str
      matmul: Callable[[np.ndarray, np.ndarray], np.ndarray]  # 2-D int8 (M,K)@(K,N) -> int32
      available: bool
      reason: str = ""          # why unavailable
      exact: bool = True        # promised bit-exact vs reference
      max_macs: int | None = None  # skip larger cases (slow simulators)
  def get_backends() -> dict[str, Backend]
  def check_exact(b: Backend, a, w) -> tuple[bool, int]  # (bit-exact, max |diff|)
  ```
  Registered names: `reference-int64`, `numpy-blas` (golden), `systolic-cycle` (32×32, `max_macs=2_000_000`), `systolic-fast`. Later tasks add `systolic-cycle-batched` and `metal`.
- [ ] **Step 1: Failing tests** `test_registry_names`, `test_every_available_backend_exact` (parametrized over the registry, shape (5,70,33)), `test_check_exact_reports_diff` (a fake backend returning ref+1 → (False, 1)).
- [ ] **Step 2:** Run. Expected: FAIL (import error).
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `uv run pytest -q`. Expected: pass.
- [ ] **Step 5:** Commit: `feat: common int8 backend interface`.

### Task 3: Benchmark CLI

**Files:**
- Create: `src/tiny_accel/bench.py`, `results/.gitkeep`
- Test: `tests/test_bench.py`

**Interfaces:**
- Consumes: `backends.get_backends`, `backends.check_exact`.
- Produces: `machine_info() -> dict` (keys: `chip` from `sysctl -n machdep.cpu.brand_string` else `platform.processor()`, `memory_gb`, `os`, `python`, `numpy`, `torch`, `mps_available`); `Case(name: str, a: np.ndarray, w: np.ndarray, note: str)`; `default_cases(suite: str) -> list[Case]`; `run(cases, backends, repeats: int) -> list[dict]` (each row: `backend, case, M, K, N, median_s, min_s, gops, exact, max_abs_diff, skipped_reason`); `main(argv) -> int`.
- CLI: `python -m tiny_accel.bench [--suite quick|full] [--backends a,b] [--repeats N] [--out DIR]`. Writes `DIR/<chip-slug>-<YYYYmmdd-HHMMSS>.json` (`{"machine":…, "rows":…}`) and prints a markdown table. GOP/s = 2·M·K·N / median_s / 1e9.
- Suites. `quick`: tiny-GPT decode shapes 1×128×384, 1×512×128, 1×128×65; GPT-2-shaped 1×768×3072 and 64×768×3072 (seeded random int8). `full` adds 1×768×50257 and 256×768×3072. Cases over a backend's `max_macs` are skipped with a reason. If `checkpoints/model.pt` exists, add row `tiny-gpt int8 decode` (golden decode tok/s over 128 tokens); otherwise skip it with reason "no checkpoint".
- [ ] **Step 1: Failing tests** `test_machine_info_keys`, `test_run_rows_have_fields` (2 backends × 1 tiny case), `test_unavailable_backend_skipped_not_crash`, `test_max_macs_skip`, `test_main_writes_unique_json` (two calls with `--out tmp_path` → 2 files), `test_missing_checkpoint_skips_decode` (monkeypatch path).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `uv run pytest -q` passes. Then `uv run python -m tiny_accel.bench --suite quick`. Expected: a table where every row says `exact=True`, and one JSON file in `results/`.
- [ ] **Step 5:** Commit code + the M2 result JSON: `feat: portable int8 benchmark (M2 results)`.

### Task 4: Optimize the simulator, keep the original

**Files:**
- Modify: `src/tiny_accel/systolic.py` (add `run_tiles_batched`, mode `"cycle-batched"`; fast mode uses `golden.int8_matmul`)
- Modify: `src/tiny_accel/backends.py` (register `systolic-cycle-batched`, `max_macs=None`)
- Test: `tests/test_systolic.py`

**Interfaces:**
- Produces: `run_tiles_batched(A_tiles: np.ndarray, W_tiles: np.ndarray, cfg) -> tuple[np.ndarray, int]`. A_tiles has shape (T, M, R), W_tiles (T, R, C), and the output is (T, M, C) int32 with cycles summed over tiles. It is the same per-cycle register update as `run_tile` with a leading tile axis. `matmul(..., mode="cycle-batched")` builds all K×N tiles at once and sums K-tiles into the accumulator.
- [ ] **Step 1: Failing tests** `test_batched_matches_cycle_mode` (parametrize M∈{1,7}, K∈{1,33,96}, N∈{1,40}, array 8×8 and 32×32: same output **and** same `Stats` cycles/tiles as `"cycle"`), `test_fast_mode_still_exact_at_k_max_edge`.
- [ ] **Step 2:** Run. Expected: FAIL (unknown mode).
- [ ] **Step 3:** Implement. `run_tile` stays unchanged.
- [ ] **Step 4:** `uv run pytest -q` passes. Then `uv run python -m tiny_accel.bench --backends systolic-cycle,systolic-cycle-batched,systolic-fast,numpy-blas`. Record the speedup on 1×768×3072. Baseline: 1.271 s in `"cycle"`.
- [ ] **Step 5:** Commit: `perf: batched cycle-level systolic mode; BLAS fast mode`.

### Task 5: Metal backend with CPU fallback

**Files:**
- Create: `src/tiny_accel/metal_backend.py`
- Modify: `src/tiny_accel/backends.py` (register `metal`)
- Test: `tests/test_metal.py`

**Interfaces:**
- Produces: `metal_status() -> tuple[bool, str]` (needs `torch.backends.mps.is_available()` and `hasattr(torch.mps, "compile_shader")`); `metal_matmul(a: np.ndarray, w: np.ndarray) -> np.ndarray` (int8 2-D → int32); `matmul_with_fallback(a, w) -> tuple[np.ndarray, str]` (returns the device used, `"metal"` or `"cpu"`, and falls back to `golden.int8_matmul`).
- Kernel: one thread per output (row, col), int32 accumulate, threadgroup-tiled 16×16 with K-tiles in threadgroup memory. Bounds checks handle edges. Weights are uploaded once per `w` (cache keyed by `id(w)`), so the timing measures compute, not host copies. A sync (`torch.mps.synchronize()`) runs before returning.
- [ ] **Step 1: Failing tests** `test_metal_exact` (skip if unavailable; shapes (1,1,1), (1,768,3072), (3,70,50257), (17,K_MAX,2) with ±127), `test_fallback_when_unavailable` (monkeypatch `metal_status` → (False, "x"): result exact, device `"cpu"`), `test_backend_reports_reason_when_unavailable`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `uv run pytest -q` passes. Then `uv run python -m tiny_accel.bench --suite full`: `metal` rows show `exact=True`.
- [ ] **Step 5:** Commit: `feat: exact int8 Metal backend with CPU fallback`.

### Task 6: Real GPT-2 matrix case

**Files:**
- Create: `src/tiny_accel/gpt2_matrix.py`
- Modify: `src/tiny_accel/bench.py` (add case `gpt2-small L0 mlp.c_fc (real weights)` when cached or `--fetch`)
- Modify: `pyproject.toml` (pytest marker `network`)
- Test: `tests/test_gpt2_matrix.py`

**Interfaces:**
- Produces: `read_header(fetch: Callable[[int, int], bytes]) -> tuple[dict, int]` (safetensors JSON header, data offset); `read_tensor(fetch, header, offset, name, rows: list[int] | None = None) -> np.ndarray` (fp32; `rows` fetches only those rows); `http_fetcher(url) -> Callable[[int,int], bytes]` (Range requests, urllib, 30 s timeout, raises `FetchError` with a one-line message); `load_layer0_fc(cache_dir="data/gpt2", fetch=None) -> dict` (keys `W` (768,3072), `b`, `x` (16,768) = `ln_1(wte[TOKEN_IDS] + wpe[0:16])`, `TOKEN_IDS`, `commit`), cached as `.npz`; `demo(backend_names) -> list[dict]`, which compares the float result `x@W+b` with int8 (`quantize` x per row, W per column, dequantize + bias). It reports bit-exactness of each backend's int32 accumulator vs the reference, and the int8-vs-float max relative error. It prints the label "one matrix of GPT-2 layer 0 — not the full model".
- `TOKEN_IDS`: 16 fixed ids, chosen once and written into the code.
- [ ] **Step 1: Failing tests** (offline): `test_parse_synthetic_safetensors` (write a file with two tensors, fetch from bytes), `test_row_subset_fetch`, `test_fetch_error_is_clear` (fetcher raising → `FetchError` message names the URL); `@pytest.mark.network test_real_layer0_shapes`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Pin the `<commit>` constant.
- [ ] **Step 4:** `uv run pytest -q` passes offline. Then `TINY_ACCEL_NETWORK=1 uv run pytest -q -m network` and `uv run python -m tiny_accel.gpt2_matrix`. Expected: every backend's accumulator is bit-exact, and the relative error is printed.
- [ ] **Step 5:** Commit: `feat: real GPT-2 layer-0 matrix demo via range-fetched safetensors`.

### Task 7: Core ML comparison (only if compatible)

**Files:**
- Create: `src/tiny_accel/coreml_compare.py`
- Modify: `pyproject.toml` (`[dependency-groups] mac = ["coremltools"]`)
- Test: `tests/test_coreml_compare.py` (`pytest.importorskip("coremltools")`)

**Interfaces:**
- Consumes: `gpt2_matrix.load_layer0_fc`.
- Produces: `coreml_status() -> tuple[bool, str]`; `run_coreml(W, b, x, compute_units: str = "ALL") -> dict` (`median_s`, `max_rel_err` vs float, `compute_units`; never `exact`). It traces a one-layer `torch.nn.Linear` and converts with `ct.convert(..., compute_precision=FLOAT16)`.
- [ ] **Step 1:** `uv sync --group mac`. If the install or the import fails on Python 3.12, stop. Record the error in the M4 guide as "untested here" and skip the remaining steps.
- [ ] **Step 2: Failing test** `test_coreml_close_to_float` (max rel err < 1e-2).
- [ ] **Step 3:** Implement. Add `--coreml` to `bench.py`, which adds a `coreml-<units>` row with `exact` = "n/a (fp16)".
- [ ] **Step 4:** `uv run --group mac pytest -q` passes. Then `uv run --group mac python -m tiny_accel.bench --coreml`.
- [ ] **Step 5:** Commit: `feat: optional Core ML comparison on the GPT-2 matrix`.

### Task 8: M4 Mac mini guide + README

**Files:**
- Create: `docs/m4-mac-mini.md`
- Modify: `README.md` (short "Benchmark on your Mac" section linking the guide, plus the measured M2 table from `results/`)

Guide contents: prerequisites (Xcode Command Line Tools, uv); clone + `uv sync` (+ `--group mac`); data/checkpoint steps from the README; exact commands: `uv run pytest -q`, `bench --suite quick|full`, `gpt2_matrix`, `bench --coreml`, `measure_gpu --device mps|cpu`. Also: how to read the JSON, how to compare it with the M2 file, and what "exact" vs "n/a (fp16)" means. A plain statement: "No M4 numbers are in this repo until someone runs this."
- [ ] **Step 1:** Write the guide. On this M2, run every command it lists, top to bottom, in a clean clone (`git clone . /tmp/...` in the scratchpad). Fix any command that fails.
- [ ] **Step 2:** `uv run pytest -q` passes.
- [ ] **Step 3:** Commit: `docs: M4 Mac mini benchmark guide`.

---

## Next: Phase 2 (separate plan after this lands)
TPU-v1-style GPT-2 chip model: weights streamed through a Weight FIFO from off-chip DRAM (DDR3 34 GB/s vs GDDR5/HBM what-ifs), a 256×256 array, a Unified Buffer that holds activations + KV cache, batched decode with the batch capped by KV capacity, an int8×int16 mode for layers that break greedy agreement, and the full GPT-2 golden model checked against Hugging Face greedy text. The M4 bench results from Task 8 become the yardstick.
