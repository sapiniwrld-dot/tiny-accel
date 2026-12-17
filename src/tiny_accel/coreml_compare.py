"""Optional Core ML comparison on the real GPT-2 matrix (macOS only).

Core ML runs the layer as fp16 (`compute_precision=FLOAT16`), so the result
is close to float but never bit-exact: rows carry exact = "n/a (fp16)".
Timing is one `predict()` call: numpy float32 in, numpy out (full cost).
Model conversion and compilation are done once, before timing.

    uv sync --group mac
    uv run --group mac python -m tiny_accel.coreml_compare [--units ALL]
"""

import argparse
import platform
import statistics
import sys
import time
import warnings

import numpy as np

UNITS = ("ALL", "CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE")


def coreml_status() -> tuple[bool, str]:
    """(usable, reason). Core ML prediction needs macOS and coremltools."""
    if platform.system() != "Darwin":
        return False, "Core ML needs macOS"
    try:
        import coremltools  # noqa: F401
    except ImportError as e:
        return False, f"coremltools not installed ({e}); run: uv sync --group mac"
    return True, ""


def run_coreml(W: np.ndarray, b: np.ndarray, x: np.ndarray,
               compute_units: str = "ALL", repeats: int = 20) -> dict:
    """y = x @ W + b through Core ML fp16; median predict time and error vs float."""
    import coremltools as ct
    import torch

    if compute_units not in UNITS:
        raise ValueError(f"compute_units must be one of {UNITS}")
    K, N = W.shape
    lin = torch.nn.Linear(K, N)
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(np.ascontiguousarray(W.T)))
        lin.bias.copy_(torch.from_numpy(b))
    lin.eval()
    x = np.ascontiguousarray(x, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(lin, torch.from_numpy(x))
        model = ct.convert(traced, convert_to="mlprogram",
                           inputs=[ct.TensorType(name="x", shape=x.shape,
                                                 dtype=np.float32)],
                           compute_precision=ct.precision.FLOAT16,
                           compute_units=ct.ComputeUnit[compute_units])
    out_name = model.get_spec().description.output[0].name
    feed = {"x": x}
    y = np.asarray(model.predict(feed)[out_name], dtype=np.float64)  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(feed)
        times.append(time.perf_counter() - t0)
    yf = x.astype(np.float64) @ W.astype(np.float64) + b
    rel = float(np.max(np.abs(y - yf)) / np.max(np.abs(yf)))
    return {"median_s": statistics.median(times), "max_rel_err": rel,
            "compute_units": compute_units}


def main(argv=None) -> int:
    from .gpt2_matrix import LABEL, FetchError, load_layer0_fc

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--units", default="ALL", choices=UNITS)
    args = ap.parse_args(argv)
    ok, why = coreml_status()
    if not ok:
        print(f"Core ML unavailable: {why}", file=sys.stderr)
        return 1
    try:
        d = load_layer0_fc()
    except FetchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    r = run_coreml(d["W"], d["b"], d["x"], args.units)
    print(f"Core ML ({r['compute_units']}, fp16) on {LABEL}: "
          f"{r['median_s'] * 1e3:.3f} ms per predict, "
          f"rel_err vs float {r['max_rel_err']:.4f}, exact: n/a (fp16)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
