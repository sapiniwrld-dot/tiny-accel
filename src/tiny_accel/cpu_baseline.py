"""Optimized CPU baseline: single-thread C/NEON int8 decode of the tiny GPT.

    uv run python -m tiny_accel.cpu_baseline

PyTorch eager spends most of its time on framework overhead at this model
size. This measures what the same CPU does without it: cpu_decoder.c runs the
quantization scheme of golden.Int8Ops with a KV cache. Same workload as
measure_gpu.py: batch 1, greedy, one token at a time from an empty context.

Needs a C compiler and an Arm CPU with the dot-product extension.
"""

import argparse
import ctypes
import os
import platform
import statistics
import subprocess
import tempfile
import time
from dataclasses import asdict
from functools import cache
from pathlib import Path

import numpy as np

from .golden import Int8Ops, load_checkpoint, params_from_state_dict
from .model import GPT, GPTConfig

SOURCE = Path(__file__).with_name("cpu_decoder.c")
CFLAGS = ["-O3", "-mcpu=native", "-std=c11", "-Wall", "-shared", "-fPIC"]


def _floats(a):
    return np.ascontiguousarray(a, np.float32).ctypes.data_as(
        ctypes.POINTER(ctypes.c_float))


@cache
def load_library() -> ctypes.CDLL:
    """Compile cpu_decoder.c and load it. Raises RuntimeError if it can't."""
    if platform.machine() not in ("arm64", "aarch64"):
        raise RuntimeError("the native CPU baseline needs an Arm CPU")
    with tempfile.TemporaryDirectory() as tmp:
        lib_path = Path(tmp) / "cpu_decoder.so"
        cmd = [os.environ.get("CC", "cc"), *CFLAGS, str(SOURCE), "-o",
               str(lib_path), "-lm"]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except FileNotFoundError as e:
            raise RuntimeError(f"no C compiler found: {cmd[0]}") from e
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"compile failed:\n{e.stderr}") from e
        lib = ctypes.CDLL(str(lib_path))
    i, p = ctypes.c_int, ctypes.c_void_p
    f = ctypes.POINTER(ctypes.c_float)
    lib.ta_new.argtypes, lib.ta_new.restype = [i] * 5 + [f] * 4, p
    lib.ta_set_norms.argtypes = [p, i, f, f, f, f]
    lib.ta_set_linear.argtypes = [p, i, i, i, i, p, f, f]
    lib.ta_step.argtypes = [p, i, i, f]
    lib.ta_generate.argtypes = [p, i, i, p]
    lib.ta_free.argtypes = [p]
    for fn in (lib.ta_set_norms, lib.ta_set_linear, lib.ta_step,
               lib.ta_generate, lib.ta_free):
        fn.restype = None
    return lib


class NativeDecoder:
    """Batch-1 int8 KV-cache decoder running in C."""

    def __init__(self, P: dict, cfg: dict):
        C, H = cfg["n_embd"], cfg["n_head"]
        if C % 4 or C % H:
            raise ValueError("n_embd must be a multiple of 4 and of n_head")
        self._handle = None
        self.lib = load_library()
        self.vocab, self.block = cfg["vocab_size"], cfg["block_size"]
        ops = Int8Ops(P, cfg)  # reuse the golden model's weight quantization
        self._handle = self.lib.ta_new(
            self.vocab, self.block, cfg["n_layer"], H, C,
            _floats(P["tok_emb.weight"]), _floats(P["pos_emb.weight"]),
            _floats(P["ln_f.weight"]), _floats(P["ln_f.bias"]))
        for l in range(cfg["n_layer"]):
            p = f"blocks.{l}."
            self.lib.ta_set_norms(self._handle, l, *(
                _floats(P[p + n]) for n in ("ln1.weight", "ln1.bias",
                                            "ln2.weight", "ln2.bias")))
            for which, n in enumerate(("qkv", "proj", "fc", "out")):
                self._set_linear(ops, l, which, p + n)
        self._set_linear(ops, 0, 4, "head")

    def _set_linear(self, ops, layer, which, name):
        w = np.ascontiguousarray(ops.Wq[name])
        self.lib.ta_set_linear(self._handle, layer, which, *w.shape,
                               w.ctypes.data, _floats(ops.sw[name]),
                               _floats(ops.b[name]))

    def step(self, token: int, pos: int) -> np.ndarray:
        """Logits for `token` at `pos`. Positions must be run in order."""
        if not (0 <= token < self.vocab and 0 <= pos < self.block):
            raise ValueError("token or position out of range")
        out = np.empty(self.vocab, np.float32)
        self.lib.ta_step(self._handle, token, pos, _floats(out))
        return out

    def generate(self, first_token: int, n: int) -> np.ndarray:
        """Greedy decode of n tokens from an empty context."""
        if not (0 <= first_token < self.vocab and 0 <= n <= self.block):
            raise ValueError("token or length out of range")
        out = np.empty(n, np.int32)
        self.lib.ta_generate(self._handle, first_token, n, out.ctypes.data)
        return out

    def __del__(self):
        if getattr(self, "_handle", None):
            self.lib.ta_free(self._handle)
            self._handle = None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="checkpoints/model.pt")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=2000)
    args = p.parse_args(argv)

    if Path(args.ckpt).exists():
        cfg, _, P = load_checkpoint(args.ckpt)
        weights = args.ckpt
    else:  # the work done does not depend on the weight values
        model = GPT(GPTConfig())
        cfg, P = asdict(model.cfg), params_from_state_dict(model.state_dict())
        weights = "random (no checkpoint; same work per token)"
    dec = NativeDecoder(P, cfg)
    n = min(args.tokens, cfg["block_size"])

    for _ in range(200):  # warmup: caches and clock ramp-up
        dec.generate(0, n)
    times = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        dec.generate(0, n)
        times.append(time.perf_counter() - t0)

    med = statistics.median(times)
    print(f"device: cpu ({platform.machine()} {platform.platform()})  "
          f"C/NEON int8, 1 thread")
    print(f"weights: {weights}")
    print(f"batch-1 decode, {n} tokens, KV cache, median of {args.repeats}: "
          f"{med * 1e3:.3f} ms")
    print(f"  {med / n * 1e6:,.2f} us/token  ->  {n / med:,.0f} tokens/s")
    print(f"  best run: {n / min(times):,.0f} tokens/s")


if __name__ == "__main__":
    main()
