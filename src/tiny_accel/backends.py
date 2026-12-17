"""One interface for every int8 x int8 -> int32 matmul implementation.

Each backend offers two ways to run, so the benchmark can show both costs:

* `matmul(a, w)` - the full cost: numpy int8 in, numpy int32 out, with every
  conversion, upload, device sync and download included. No caching.
* `prepare(a, w)` - does the conversions/uploads once and returns a closure
  that runs only the computation (plus a device sync for GPU backends).
  `finish(closure())` turns the closure's result into a numpy int32 array.

Every backend is checked against reference.ref_matmul_int64, which shares
no code with the backends.
"""

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import golden, systolic
from .reference import int64_product, ref_matmul_int64


def _identity(x):
    return x


@dataclass
class Backend:
    name: str
    matmul: Callable[[np.ndarray, np.ndarray], np.ndarray]
    available: bool
    reason: str = ""             # why it is unavailable
    exact: bool = True           # promised bit-exact vs the reference
    max_macs: int | None = None  # skip larger cases (slow simulators)
    prepare: Callable[[np.ndarray, np.ndarray], Callable[[], Any]] | None = None
    finish: Callable[[Any], np.ndarray] = field(default=_identity)
    note: str = ""

    def __post_init__(self):
        if self.prepare is None:
            mm = self.matmul
            self.prepare = lambda a, w: (lambda: mm(a, w))


def check_exact(b: Backend, a: np.ndarray, w: np.ndarray) -> tuple[bool, int]:
    """(bit-exact vs reference, max |difference|) for one product."""
    ref = ref_matmul_int64(a, w).astype(np.int64)
    out = np.asarray(b.matmul(a, w)).astype(np.int64)
    if out.shape != ref.shape:
        return False, -1
    diff = int(np.max(np.abs(out - ref))) if ref.size else 0
    return diff == 0, diff


# ------------------------------------------------------------ CPU backends

def _ref_prepare(a, w):
    a64, w64 = a.astype(np.int64), w.astype(np.int64)
    return lambda: int64_product(a64, w64)


def _blas_prepare(a, w):
    a64, w64 = a.astype(np.float64), w.astype(np.float64)
    return lambda: np.matmul(a64, w64)


def _to_i32(x):
    return np.asarray(x).astype(np.int32)


def _systolic(mode: str, array=(32, 32)):
    cfg = systolic.ArrayConfig(*array)
    return lambda a, w: systolic.matmul(a, w, cfg, mode=mode)


_FACTORIES: list[Callable[[], Backend]] = []


def register(factory: Callable[[], Backend]) -> Callable[[], Backend]:
    _FACTORIES.append(factory)
    return factory


register(lambda: Backend(
    "reference-int64", ref_matmul_int64, True, prepare=_ref_prepare,
    finish=_to_i32, note="independent integer reference (numpy int64)"))
register(lambda: Backend(
    "numpy-blas", golden.int8_matmul, True, prepare=_blas_prepare,
    finish=_to_i32, note="golden model path: int8 via float64 BLAS (exact)"))
register(lambda: Backend(
    "systolic-cycle", _systolic("cycle"), True, max_macs=3_000_000,
    note="original register-level simulator, 32x32 array"))
register(lambda: Backend(
    "systolic-cycle-batched", _systolic("cycle-batched"), True,
    max_macs=200_000_000,
    note="same register-level steps, all tiles at once, 32x32 array"))
register(lambda: Backend(
    "systolic-fast", _systolic("fast"), True,
    note="simulator closed-form mode, 32x32 array"))


def get_backends() -> dict[str, Backend]:
    out = {}
    for f in _FACTORIES:
        b = f()
        out[b.name] = b
    return out


# Registers "metal" and "auto". Imported last: it needs Backend/register.
from . import metal_backend  # noqa: E402,F401
