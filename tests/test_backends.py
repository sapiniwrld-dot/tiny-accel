import numpy as np
import pytest

from tiny_accel.backends import Backend, check_exact, get_backends

rng = np.random.default_rng(2)
A = rng.integers(-127, 128, (5, 70), dtype=np.int8)
W = rng.integers(-127, 128, (70, 33), dtype=np.int8)


def test_registry_names():
    names = set(get_backends())
    assert {"reference-int64", "numpy-blas", "systolic-cycle",
            "systolic-fast"} <= names


@pytest.mark.parametrize("name", sorted(get_backends()))
def test_every_available_backend_exact(name):
    b = get_backends()[name]
    if not b.available:
        pytest.skip(b.reason)
    assert check_exact(b, A, W) == (True, 0)


@pytest.mark.parametrize("name", sorted(get_backends()))
def test_prepared_compute_matches_matmul(name):
    b = get_backends()[name]
    if not b.available:
        pytest.skip(b.reason)
    run = b.prepare(A, W)
    out = b.finish(run())
    assert np.array_equal(out, b.matmul(A, W))


def test_check_exact_reports_diff():
    from tiny_accel.reference import ref_matmul_int64

    fake = Backend("off-by-one", lambda a, w: ref_matmul_int64(a, w) + 1,
                   available=True)
    assert check_exact(fake, A, W) == (False, 1)
