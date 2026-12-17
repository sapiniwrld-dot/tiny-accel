import json

import numpy as np

from tiny_accel import bench
from tiny_accel.backends import Backend, get_backends

ROW_KEYS = {"backend", "case", "M", "K", "N", "e2e_median_s", "e2e_min_s",
            "compute_median_s", "gops_e2e", "gops_compute", "exact",
            "max_abs_diff", "repeats", "skipped_reason"}


def tiny_case():
    rng = np.random.default_rng(3)
    return bench.Case("tiny", rng.integers(-127, 128, (2, 16), dtype=np.int8),
                      rng.integers(-127, 128, (16, 8), dtype=np.int8), "")


def test_machine_info_keys():
    info = bench.machine_info()
    assert {"chip", "memory_gb", "os", "python", "numpy", "torch",
            "mps_available"} <= set(info)


def test_run_rows_have_fields():
    bs = get_backends()
    rows = bench.run([tiny_case()], [bs["numpy-blas"], bs["systolic-fast"]],
                     repeats=2)
    assert len(rows) == 2
    for r in rows:
        assert ROW_KEYS <= set(r)
        assert r["exact"] is True and r["max_abs_diff"] == 0
        assert r["e2e_median_s"] > 0 and r["compute_median_s"] > 0
        assert r["skipped_reason"] == ""


def test_unavailable_backend_skipped_not_crash():
    b = Backend("ghost", lambda a, w: None, available=False, reason="no gpu")
    (row,) = bench.run([tiny_case()], [b], repeats=1)
    assert row["skipped_reason"] == "unavailable: no gpu"
    assert row["e2e_median_s"] is None


def test_max_macs_skip():
    b = get_backends()["numpy-blas"]
    b.max_macs = 10
    (row,) = bench.run([tiny_case()], [b], repeats=1)
    assert row["skipped_reason"].startswith("too slow")


def test_main_writes_unique_json(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "CHECKPOINT", tmp_path / "missing.pt")
    argv = ["--suite", "quick", "--backends", "numpy-blas", "--repeats", "1",
            "--out", str(tmp_path)]
    assert bench.main(argv) == 0
    assert bench.main(argv) == 0
    files = sorted(tmp_path.glob("*.json"))
    assert len(files) == 2
    data = json.loads(files[0].read_text())
    assert data["machine"]["chip"] and data["rows"]


def test_missing_checkpoint_skips_decode(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "CHECKPOINT", tmp_path / "missing.pt")
    row = bench.decode_row(tokens=4)
    assert row["skipped_reason"] == "no checkpoint"


def test_decode_row_checks_against_reference():
    if not bench.CHECKPOINT.exists():
        import pytest
        pytest.skip("no checkpoint")
    row = bench.decode_row(tokens=4)
    assert row["exact"] is True and row["tokens_per_s"] > 0


def test_extra_cases_gpt2_only_when_cached(tmp_path):
    import numpy as np
    from tiny_accel import bench, gpt2_matrix

    assert bench.extra_cases(cache_dir=tmp_path) == []
    rng = np.random.default_rng(1)
    np.savez(gpt2_matrix.cache_path(tmp_path),
             W=rng.standard_normal((768, 3072)).astype(np.float32),
             b=np.zeros(3072, np.float32),
             x=rng.standard_normal((16, 768)).astype(np.float32),
             TOKEN_IDS=np.array(gpt2_matrix.TOKEN_IDS))
    (case,) = bench.extra_cases(cache_dir=tmp_path)
    assert case.name == "gpt2-small L0 mlp.c_fc (real weights)"
    assert case.a.shape == (16, 768) and case.a.dtype == np.int8
    assert case.w.shape == (768, 3072) and case.w.dtype == np.int8
    assert "real" in case.note


class _DroppedBody:
    """urlopen result whose body read fails mid-transfer."""

    status = 206

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, *a):
        import http.client
        raise http.client.IncompleteRead(b"")


def _no_cache(monkeypatch, tmp_path):
    from tiny_accel import gpt2_matrix
    monkeypatch.setattr(gpt2_matrix, "cache_path",
                        lambda cache_dir="": tmp_path / "missing.npz")


def test_fetch_dropped_connection_skips_case(monkeypatch, tmp_path, capsys):
    import urllib.request
    from tiny_accel import bench

    _no_cache(monkeypatch, tmp_path)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _DroppedBody())
    assert bench.extra_cases(fetch=True, cache_dir=tmp_path) == []
    err = capsys.readouterr().err.strip()
    assert err.startswith("skipping") and "\n" not in err


def test_fetch_network_down_bench_main_still_writes(monkeypatch, tmp_path):
    import urllib.request
    from tiny_accel import bench

    def down(*a, **k):
        raise OSError("network down")

    _no_cache(monkeypatch, tmp_path)
    monkeypatch.setattr(urllib.request, "urlopen", down)
    out = tmp_path / "res"
    rc = bench.main(["--fetch", "--backends", "numpy-blas", "--no-decode",
                     "--repeats", "1", "--out", str(out)])
    assert rc == 0 and len(list(out.glob("*.json"))) == 1


def test_malformed_safetensors_is_fetch_error(tmp_path):
    import pytest
    from tiny_accel import gpt2_matrix

    junk = b"\x10\x00\x00\x00\x00\x00\x00\x00" + b"not json at all!" + b"\x00" * 64
    with pytest.raises(gpt2_matrix.FetchError):
        gpt2_matrix.load_layer0_fc(tmp_path, fetch=lambda s, e: junk[s:e + 1])


def test_backend_error_becomes_skipped_row_not_crash():
    def broken(a, w):
        raise RuntimeError("GPU out of memory")

    bad = Backend("broken", broken, True)
    good = get_backends()["numpy-blas"]
    rows = bench.run([tiny_case()], [bad, good], repeats=1)
    assert rows[0]["skipped_reason"] == "error: RuntimeError: GPU out of memory"
    assert rows[1]["exact"] is True and rows[1]["e2e_median_s"] > 0


def test_decode_row_warms_up_and_reports_median_of_runs(monkeypatch):
    import pytest
    from tiny_accel import golden

    if not bench.CHECKPOINT.exists():
        pytest.skip("no checkpoint")
    calls = []
    real = golden.decode_step
    monkeypatch.setattr(golden, "decode_step",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    row = bench.decode_row(tokens=4)
    assert row["runs"] == 3 and row["exact"] is True
    assert len(calls) == 4 * (1 + 3 + 1)  # warm-up, 3 timed, reference


def test_default_paths_do_not_depend_on_cwd(tmp_path, monkeypatch):
    from pathlib import Path
    from tiny_accel import gpt2_matrix

    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    assert bench.CHECKPOINT == repo / "checkpoints" / "model.pt"
    assert gpt2_matrix.cache_path().parent == repo / "data" / "gpt2"


def test_machine_info_labels_macos_version():
    import platform
    import pytest

    if platform.system() != "Darwin":
        pytest.skip("macOS only")
    info = bench.machine_info()
    assert info["os"] == f"macOS {platform.mac_ver()[0]}"
