"""Portable int8 benchmark: time, throughput and correctness per backend.

    uv run python -m tiny_accel.bench                 # quick suite
    uv run python -m tiny_accel.bench --suite full
    uv run python -m tiny_accel.bench --backends numpy-blas,metal

For every backend x case it reports two times:
* e2e      - the full cost of one call: numpy int8 in, numpy int32 out,
             including dtype conversions, uploads to the GPU, sync, download.
* compute  - inputs already converted/resident; only the matmul (+ sync).
Each result is also checked bit for bit against reference.ref_matmul_int64.

Results are MEASURED on the machine that runs this script and nowhere else.
They are printed as a table and written as JSON to results/ with the
machine's details, so runs on different Macs can be compared.
"""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .backends import Backend, check_exact, get_backends

# Repo root (uv sync installs the package in editable mode), so the checkpoint
# is found whatever the current directory is.
ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "checkpoints" / "model.pt"
DECODE_RUNS = 3  # timed decode runs, after one untimed warm-up
SLOW_S = 0.5  # one run slower than this: don't repeat it


@dataclass
class Case:
    name: str
    a: np.ndarray
    w: np.ndarray
    note: str = ""


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def machine_info() -> dict:
    import torch

    mem = _sysctl("hw.memsize")
    mps = bool(getattr(torch.backends, "mps", None)
               and torch.backends.mps.is_available())
    return {
        "chip": _sysctl("machdep.cpu.brand_string") or platform.processor()
                or platform.machine(),
        "memory_gb": round(int(mem) / 2**30, 1) if mem.isdigit() else None,
        "os": (f"macOS {platform.mac_ver()[0]}" if platform.mac_ver()[0]
               else f"{platform.system()} {platform.release()}"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "mps_available": mps,
    }


def _rand_case(name, M, K, N, note, seed):
    rng = np.random.default_rng(seed)
    return Case(name, rng.integers(-127, 128, (M, K), dtype=np.int8),
                rng.integers(-127, 128, (K, N), dtype=np.int8), note)


def default_cases(suite: str = "quick") -> list[Case]:
    shapes = [
        ("tiny-gpt qkv (decode)", 1, 128, 384, "shape of the trained tiny GPT"),
        ("tiny-gpt mlp out (decode)", 1, 512, 128, "shape of the trained tiny GPT"),
        ("tiny-gpt head (decode)", 1, 128, 65, "shape of the trained tiny GPT"),
        ("gpt2 mlp fc, 1 token", 1, 768, 3072, "GPT-2 small shape, random int8"),
        ("gpt2 mlp fc, 64 tokens", 64, 768, 3072, "GPT-2 small shape, random int8"),
    ]
    if suite == "full":
        shapes += [
            ("gpt2 head, 1 token", 1, 768, 50257, "GPT-2 small shape, random int8"),
            ("gpt2 mlp fc, 256 tokens", 256, 768, 3072,
             "GPT-2 small shape, random int8"),
        ]
    return [_rand_case(n, M, K, N, note, i)
            for i, (n, M, K, N, note) in enumerate(shapes)]


def _time(fn, repeats: int) -> tuple[float, float, int]:
    """(median s, min s, runs timed). A warm-up run is timed too; if it is
    slower than SLOW_S it is the only run."""
    t = time.perf_counter()
    fn()
    first = time.perf_counter() - t
    if first > SLOW_S or repeats <= 1:
        return first, first, 1
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times), min(times), repeats


def _row(b: Backend, c: Case) -> dict:
    M, K = c.a.shape
    N = c.w.shape[1]
    return {"backend": b.name, "case": c.name, "M": M, "K": K, "N": N,
            "e2e_median_s": None, "e2e_min_s": None, "compute_median_s": None,
            "gops_e2e": None, "gops_compute": None, "exact": None,
            "max_abs_diff": None, "repeats": 0, "skipped_reason": "",
            "note": c.note}


def run(cases: list[Case], backends: list[Backend], repeats: int = 5) -> list[dict]:
    rows = []
    for c in cases:
        for b in backends:
            r = _row(b, c)
            rows.append(r)
            macs = r["M"] * r["K"] * r["N"]
            if not b.available:
                r["skipped_reason"] = f"unavailable: {b.reason}"
                continue
            if b.max_macs is not None and macs > b.max_macs:
                r["skipped_reason"] = (f"too slow: {macs:,} MACs > "
                                       f"{b.max_macs:,} limit")
                continue
            try:
                r["exact"], r["max_abs_diff"] = check_exact(b, c.a, c.w)
                med, mn, n = _time(lambda: b.matmul(c.a, c.w), repeats)
                closure = b.prepare(c.a, c.w)
                cmed, _, _ = _time(closure, repeats)
            except Exception as e:  # one failing backend must not lose the run
                msg = str(e).replace("\n", " ")
                r.update(exact=None, max_abs_diff=None,
                         skipped_reason=f"error: {type(e).__name__}: {msg}")
                continue
            r.update(e2e_median_s=med, e2e_min_s=mn, compute_median_s=cmed,
                     repeats=n, gops_e2e=2 * macs / med / 1e9,
                     gops_compute=2 * macs / cmed / 1e9)
    return rows


def decode_row(tokens: int = 128) -> dict:
    """Golden int8 KV-cache decode of the trained tiny GPT, timed with the
    numpy-blas matmul and checked bit for bit against a decode that uses the
    integer reference matmul instead."""
    from . import golden
    from .reference import ref_matmul_int64

    row = {"backend": "numpy-blas", "case": "tiny-gpt int8 KV decode",
           "tokens": tokens, "seconds": None, "tokens_per_s": None,
           "runs": 0,
           "exact": None, "skipped_reason": ""}
    if not CHECKPOINT.exists():
        row["skipped_reason"] = "no checkpoint"
        return row
    cfg, _, P = golden.load_checkpoint(CHECKPOINT)
    ids = [i % cfg["vocab_size"] for i in range(min(tokens, cfg["block_size"]))]

    def decode(ops):
        cache = golden.KVCache(cfg["n_layer"])
        return [golden.decode_step(t, cache, P, cfg, ops) for t in ids]

    fast = golden.Int8Ops(P, cfg)
    decode(fast)  # warm-up, not timed
    secs = []
    for _ in range(DECODE_RUNS):
        t = time.perf_counter()
        got = decode(fast)
        secs.append(time.perf_counter() - t)
    sec = statistics.median(secs)
    want = decode(golden.Int8Ops(P, cfg, int_matmul=ref_matmul_int64))
    row.update(tokens=len(ids), seconds=sec, tokens_per_s=len(ids) / sec,
               runs=DECODE_RUNS,
               exact=all(np.array_equal(g, w) for g, w in zip(got, want)))
    return row


def _fmt_s(s):
    if s is None:
        return "-"
    return f"{s * 1e3:.3f} ms" if s < 1 else f"{s:.2f} s"


def _fmt_g(x):
    return "-" if x is None else f"{x:.3g}"


def table(rows: list[dict]) -> str:
    out = ["| case | backend | M×K×N | full cost (e2e) | compute only | "
           "GOP/s e2e | GOP/s compute | exact |",
           "|---|---|---|---:|---:|---:|---:|---|"]
    for r in rows:
        shape = f"{r['M']}×{r['K']}×{r['N']}"
        if r["skipped_reason"]:
            out.append(f"| {r['case']} | {r['backend']} | {shape} | "
                       f"skipped: {r['skipped_reason']} | | | | |")
            continue
        ex = "yes" if r["exact"] else f"NO (max diff {r['max_abs_diff']})"
        if r["exact"] is None:
            ex = r.get("exact_label", "n/a")
        out.append(f"| {r['case']} | {r['backend']} | {shape} | "
                   f"{_fmt_s(r['e2e_median_s'])} | {_fmt_s(r['compute_median_s'])} | "
                   f"{_fmt_g(r['gops_e2e'])} | {_fmt_g(r['gops_compute'])} | {ex} |")
    return "\n".join(out)


def coreml_row(d: dict, units: str = "ALL", repeats: int = 5) -> dict:
    """Core ML fp16 row for the real GPT-2 matrix (float in, float out).

    Full cost is one predict() call; there is no separate compute-only time.
    """
    from .coreml_compare import run_coreml

    M, K = d["x"].shape
    N = d["W"].shape[1]
    r = run_coreml(d["W"], d["b"], d["x"], units, repeats=repeats)
    macs = M * K * N
    row = {"backend": f"coreml-{units}", "case": GPT2_CASE, "M": M, "K": K,
           "N": N, "e2e_median_s": r["median_s"], "e2e_min_s": None,
           "compute_median_s": None, "gops_e2e": 2 * macs / r["median_s"] / 1e9,
           "gops_compute": None, "exact": None, "exact_label": "n/a (fp16)",
           "max_abs_diff": None, "max_rel_err_vs_float": r["max_rel_err"],
           "repeats": repeats, "skipped_reason": "",
           "note": "Core ML fp16, includes bias add; float x in, float y out. "
                   "W is compiled into the model (resident), so only x is sent "
                   "per call: compare with the int8 compute-only column, not "
                   "with int8 full cost, which sends W every call"}
    return row


def _out_path(out_dir: Path, chip: str) -> Path:
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in chip).strip("-")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{slug}-{stamp}.json"
    n = 1
    while path.exists():
        path = out_dir / f"{slug}-{stamp}-{n}.json"
        n += 1
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", choices=["quick", "full"], default="quick")
    ap.add_argument("--backends", default="",
                    help="comma-separated names (default: all)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-decode", action="store_true")
    ap.add_argument("--coreml", nargs="?", const="ALL", default=None,
                    metavar="UNITS", help="add a Core ML fp16 row on the real "
                    "GPT-2 matrix (ALL, CPU_ONLY, CPU_AND_GPU, CPU_AND_NE)")
    ap.add_argument("--fetch", action="store_true",
                    help="download the real GPT-2 matrix (~9.5 MB) if not cached")
    args = ap.parse_args(argv)

    all_b = get_backends()
    names = [n for n in args.backends.split(",") if n] or list(all_b)
    unknown = [n for n in names if n not in all_b]
    if unknown:
        print(f"unknown backend(s): {', '.join(unknown)}; "
              f"choose from {', '.join(all_b)}", file=sys.stderr)
        return 2
    info = machine_info()
    cases = default_cases(args.suite) + extra_cases(args.fetch)
    rows = run(cases, [all_b[n] for n in names], args.repeats)
    if args.coreml:
        rows += _coreml_rows(args.coreml, args.fetch, args.repeats)
    dec = None if args.no_decode else decode_row()

    print(f"MEASURED on: {info['chip']}, {info['memory_gb']} GB, {info['os']}, "
          f"Python {info['python']}, numpy {info['numpy']}, torch {info['torch']}, "
          f"MPS {'yes' if info['mps_available'] else 'no'}\n")
    print(table(rows))
    for r in rows:
        if r.get("note") and "real" in r["note"]:
            print(f"\nNote ({r['case']}): {r['note']}")
            break
    if dec:
        if dec["skipped_reason"]:
            print(f"\ntiny-gpt decode: skipped ({dec['skipped_reason']})")
        else:
            print(f"\ntiny-gpt int8 KV decode (golden, numpy-blas): "
                  f"{dec['tokens_per_s']:.0f} tok/s over {dec['tokens']} tokens "
                  f"(median of {dec['runs']} runs after a warm-up), "
                  f"bit-exact vs integer reference: {dec['exact']}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = _out_path(out_dir, info["chip"])
    path.write_text(json.dumps({"kind": "MEASURED", "machine": info,
                                "suite": args.suite, "rows": rows,
                                "decode": dec}, indent=1))
    print(f"\nwrote {path}")
    return 0


GPT2_CASE = "gpt2-small L0 mlp.c_fc (real weights)"


def _coreml_rows(units: str, fetch: bool, repeats: int,
                 cache_dir=None) -> list[dict]:
    from . import gpt2_matrix
    from .coreml_compare import coreml_status

    ok, why = coreml_status()
    if not ok:
        print(f"skipping Core ML: {why}", file=sys.stderr)
        return []
    cache_dir = cache_dir or gpt2_matrix.DEFAULT_CACHE
    if not (fetch or gpt2_matrix.cache_path(cache_dir).exists()):
        print("skipping Core ML: GPT-2 matrix not cached (add --fetch)",
              file=sys.stderr)
        return []
    try:
        return [coreml_row(gpt2_matrix.load_layer0_fc(cache_dir), units, repeats)]
    except gpt2_matrix.FetchError as e:
        print(f"skipping Core ML: {e}", file=sys.stderr)
        return []


def extra_cases(fetch: bool = False, cache_dir=None) -> list[Case]:
    """Cases that need optional data: the real GPT-2 matrix, when cached or
    when `fetch` is set (a failed fetch prints a note and skips the case)."""
    from . import gpt2_matrix

    cache_dir = cache_dir or gpt2_matrix.DEFAULT_CACHE
    if not (fetch or gpt2_matrix.cache_path(cache_dir).exists()):
        return []
    try:
        d = gpt2_matrix.load_layer0_fc(cache_dir)
    except gpt2_matrix.FetchError as e:
        print(f"skipping {GPT2_CASE}: {e}", file=sys.stderr)
        return []
    xq, _, wq, _ = gpt2_matrix.quantized(d)
    return [Case(GPT2_CASE, xq, wq,
                 f"real GPT-2 small weights ({gpt2_matrix.REPO}@"
                 f"{gpt2_matrix.COMMIT[:12]}), 16 tokens; "
                 f"{gpt2_matrix.LABEL}")]


if __name__ == "__main__":
    raise SystemExit(main())
