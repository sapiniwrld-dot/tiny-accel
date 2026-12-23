"""Compile and load the C decoders. Kept free of heavy imports."""

import ctypes
import os
import platform
import subprocess
import tempfile
from pathlib import Path

CFLAGS = ["-O3", "-mcpu=native", "-std=c11", "-Wall", "-shared", "-fPIC"]


def compile_library(source: Path) -> ctypes.CDLL:
    """Compile one C file and load it. Raises RuntimeError if it can't."""
    if platform.machine() not in ("arm64", "aarch64"):
        raise RuntimeError("the native CPU decoders need an Arm CPU")
    with tempfile.TemporaryDirectory() as tmp:
        lib_path = Path(tmp) / f"{source.stem}.so"
        cmd = [os.environ.get("CC", "cc"), *CFLAGS, str(source), "-o",
               str(lib_path), "-lm"]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except FileNotFoundError as e:
            raise RuntimeError(f"no C compiler found: {cmd[0]}") from e
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"compile failed:\n{e.stderr}") from e
        return ctypes.CDLL(str(lib_path))
