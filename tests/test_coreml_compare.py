"""Optional Core ML comparison: fp16, so close to float but never exact."""

import numpy as np
import pytest

ct = pytest.importorskip("coremltools")

from tiny_accel.coreml_compare import coreml_status, run_coreml  # noqa: E402


def test_coreml_close_to_float():
    ok, why = coreml_status()
    if not ok:
        pytest.skip(why)
    rng = np.random.default_rng(0)
    W = (rng.standard_normal((64, 96)) * 0.1).astype(np.float32)
    b = (rng.standard_normal(96) * 0.1).astype(np.float32)
    x = rng.standard_normal((4, 64)).astype(np.float32)
    r = run_coreml(W, b, x, compute_units="CPU_ONLY", repeats=3)
    assert r["max_rel_err"] < 1e-2
    assert r["median_s"] > 0 and r["compute_units"] == "CPU_ONLY"
    assert "exact" not in r


def test_bench_coreml_row_is_not_exact():
    from tiny_accel import bench

    ok, why = coreml_status()
    if not ok:
        pytest.skip(why)
    rng = np.random.default_rng(1)
    d = {"W": rng.standard_normal((64, 96)).astype(np.float32),
         "b": np.zeros(96, np.float32),
         "x": rng.standard_normal((4, 64)).astype(np.float32)}
    r = bench.coreml_row(d, "CPU_ONLY", repeats=2)
    assert r["backend"] == "coreml-CPU_ONLY"
    assert r["case"] == bench.GPT2_CASE
    assert r["exact"] is None and r["exact_label"] == "n/a (fp16)"
    assert r["e2e_median_s"] > 0 and r["compute_median_s"] is None
    assert "coreml-CPU_ONLY" in bench.table([r])
