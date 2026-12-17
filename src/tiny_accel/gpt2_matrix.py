"""One real GPT-2 small matrix: layer 0 `mlp.c_fc`, run through every backend.

Fetches only the bytes it needs from Hugging Face `openai-community/gpt2`
(pinned commit) with HTTP Range requests: the safetensors header, the
768x3072 weight, its bias, layer-0 ln_1, 16 rows of `wte` and `wpe`.
About 9.5 MB, cached as .npz under data/gpt2/.

This is one matrix of GPT-2 layer 0, not the full model.

    uv run python -m tiny_accel.gpt2_matrix [--backends a,b]
"""

import argparse
import http.client
import json
import struct
import tempfile
import zipfile
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

from .golden import quantize

REPO = "openai-community/gpt2"
COMMIT = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
URL = f"https://huggingface.co/{REPO}/resolve/{COMMIT}/model.safetensors"
# 16 fixed GPT-2 token ids, chosen once. Any ids work: they only pick rows of
# wte so the input looks like real layer-0 activations.
TOKEN_IDS = [464, 2068, 7586, 21831, 18045, 625, 262, 16931,
             3290, 13, 198, 40, 588, 284, 1332, 4981]
LN_EPS = 1e-5
# Repo root (the package is installed in editable mode by uv sync), so the
# cache is found whatever the current directory is.
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "data" / "gpt2"
LABEL = "one matrix of GPT-2 layer 0 — not the full model"

Fetch = Callable[[int, int], bytes]  # (start, end inclusive) -> bytes


class FetchError(RuntimeError):
    pass


def http_fetcher(url: str, timeout: float = 30.0) -> Fetch:
    """Byte-range reader over HTTP. Raises FetchError with a one-line message."""
    def fetch(start: int, end: int) -> bytes:
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if getattr(r, "status", 206) != 206:
                    # A 200 here is the whole file (~548 MB): don't read it.
                    raise FetchError(f"server ignored the byte range for {url} "
                                     f"(HTTP {r.status}, wanted 206)")
                data = r.read(end - start + 2)  # one extra byte detects overrun
        except (urllib.error.URLError, OSError, ValueError,
                http.client.HTTPException) as e:
            reason = str(getattr(e, "reason", e)).replace("\n", " ")
            raise FetchError(f"could not fetch bytes {start}-{end} of {url}: "
                             f"{reason}") from None
        if len(data) != end - start + 1:
            raise FetchError(f"server ignored the byte range for {url} "
                             f"(got {len(data)} bytes, wanted {end - start + 1})")
        return data
    return fetch


def read_header(fetch: Fetch) -> tuple[dict, int]:
    """safetensors JSON header and the byte offset where tensor data starts."""
    (n,) = struct.unpack("<Q", fetch(0, 7))
    return json.loads(fetch(8, 8 + n - 1)), 8 + n


def read_tensor(fetch: Fetch, header: dict, offset: int, name: str,
                rows: list[int] | None = None) -> np.ndarray:
    """One F32 tensor as float32. `rows` fetches only those rows, in that order."""
    meta = header[name]
    if meta["dtype"] != "F32":
        raise ValueError(f"{name}: dtype {meta['dtype']}, only F32 supported")
    shape = meta["shape"]
    start, end = meta["data_offsets"]
    if rows is None:
        raw = fetch(offset + start, offset + end - 1)
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32)
    row_len = int(np.prod(shape[1:])) * 4
    out = []
    for r in rows:
        if not 0 <= r < shape[0]:
            raise IndexError(f"{name}: row {r} out of range {shape[0]}")
        s = offset + start + r * row_len
        out.append(np.frombuffer(fetch(s, s + row_len - 1), dtype="<f4"))
    return np.stack(out).reshape([len(rows)] + shape[1:]).astype(np.float32)


def _layer_norm(x, g, b, eps=LN_EPS):
    x = x.astype(np.float64)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps) * g + b).astype(np.float32)


def cache_path(cache_dir=DEFAULT_CACHE) -> Path:
    return Path(cache_dir) / f"layer0_fc-{COMMIT[:12]}.npz"


def load_layer0_fc(cache_dir=DEFAULT_CACHE, fetch: Fetch | None = None) -> dict:
    """W (768,3072), b, x (16,768) = ln_1(wte[TOKEN_IDS] + wpe[0:16]).

    Served from the .npz cache when present and readable; otherwise (no
    cache, or a corrupt one) fetched and cached.
    """
    path = cache_path(cache_dir)
    if path.exists():
        try:
            with np.load(path) as z:
                return {"W": z["W"], "b": z["b"], "x": z["x"],
                        "TOKEN_IDS": [int(t) for t in z["TOKEN_IDS"]],
                        "commit": COMMIT}
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            pass  # corrupt cache: fetch again and overwrite it
    fetch = fetch or http_fetcher(URL)
    try:
        header, off = read_header(fetch)
        t = lambda name, rows=None: read_tensor(fetch, header, off, name, rows)
        n = len(TOKEN_IDS)
        h = t("wte.weight", TOKEN_IDS) + t("wpe.weight", list(range(n)))
        x = _layer_norm(h, t("h.0.ln_1.weight"), t("h.0.ln_1.bias"))
        d = {"W": t("h.0.mlp.c_fc.weight"), "b": t("h.0.mlp.c_fc.bias"), "x": x,
             "TOKEN_IDS": list(TOKEN_IDS), "commit": COMMIT}
    except (ValueError, KeyError, IndexError, TypeError, struct.error) as e:
        msg = str(e).replace("\n", " ")
        raise FetchError(f"malformed safetensors data from {URL}: "
                         f"{type(e).__name__}: {msg}") from None
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temp name, so two runs at once can't clash; atomic replace.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem + ".",
                                     suffix=".tmp.npz", delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez(tmp, W=d["W"], b=d["b"], x=d["x"], TOKEN_IDS=np.array(TOKEN_IDS))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return d


def quantized(d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(xq, sx, wq, sw): x per row, W per column."""
    xq, sx = quantize(d["x"], axis=1)
    wq, sw = quantize(d["W"], axis=0)
    return xq, sx, wq, sw


def demo(backend_names: list[str] | None = None, d: dict | None = None) -> list[dict]:
    """Float x@W+b vs int8 per backend: accumulator exactness and int8 error."""
    from .backends import check_exact, get_backends

    d = d if d is not None else load_layer0_fc()
    all_b = get_backends()
    names = backend_names or list(all_b)
    xq, sx, wq, sw = quantized(d)
    yf = d["x"].astype(np.float64) @ d["W"].astype(np.float64) + d["b"]
    rows = []
    for n in names:
        b = all_b[n]
        if not b.available:
            rows.append({"backend": n, "skipped": b.reason})
            continue
        if b.max_macs is not None and xq.shape[0] * xq.shape[1] * wq.shape[1] > b.max_macs:
            rows.append({"backend": n, "skipped": "case too large for this backend"})
            continue
        exact, diff = check_exact(b, xq, wq)
        acc = np.asarray(b.matmul(xq, wq)).astype(np.float64)
        y = acc * sx * sw + d["b"]
        rel = float(np.max(np.abs(y - yf)) / np.max(np.abs(yf)))
        rows.append({"backend": n, "exact": exact, "max_abs_diff": diff,
                     "rel_err_vs_float": rel})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", default="")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    args = ap.parse_args(argv)
    try:
        d = load_layer0_fc(args.cache)
    except FetchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"GPT-2 small ({REPO}@{COMMIT[:12]}) layer 0 mlp.c_fc: "
          f"x {d['x'].shape} @ W {d['W'].shape} + b")
    print(f"Label: {LABEL}\n")
    print("rel_err = max|int8 result - float result| / max|float result|")
    for r in demo([n for n in args.backends.split(",") if n] or None, d):
        if "skipped" in r:
            print(f"  {r['backend']:<22} skipped: {r['skipped']}")
        else:
            print(f"  {r['backend']:<22} int32 accumulator bit-exact: "
                  f"{'yes' if r['exact'] else 'NO (max diff %d)' % r['max_abs_diff']}"
                  f"   int8 vs float rel_err: {r['rel_err_vs_float']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
