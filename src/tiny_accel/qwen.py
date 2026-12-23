"""Run a Qwen3.5 text model on our own C/NEON decoder (qwen_decoder.c).

    uv run --group qwen python -m tiny_accel.qwen "Write a haiku about SRAM"

Reads the NVFP4 weights of a model that Ollama has already downloaded; Ollama
itself is not used. Text only. Needs macOS on Apple Silicon and a C compiler.
"""

import argparse
import ctypes
import json
import mmap
import struct
import time
from functools import cache
from pathlib import Path

import numpy as np

from .native import compile_library

SOURCE = Path(__file__).with_name("qwen_decoder.c")
OLLAMA_MODELS = Path.home() / ".ollama" / "models"
PREFIX = "language_model.model."
MLP = {"mlp.gate_proj": 0, "mlp.up_proj": 1, "mlp.down_proj": 2}
DELTA = {"linear_attn.in_proj_qkv": 3, "linear_attn.in_proj_z": 4,
         "linear_attn.out_proj": 5}
ATTN = {"self_attn.q_proj": 6, "self_attn.k_proj": 7, "self_attn.v_proj": 8,
        "self_attn.o_proj": 9}
NORMS_F32 = {"input_layernorm.weight": 0, "post_attention_layernorm.weight": 1}
ATTN_F32 = {"self_attn.q_norm.weight": 2, "self_attn.k_norm.weight": 3}
DELTA_F32 = {"linear_attn.conv1d.weight": 4, "linear_attn.in_proj_a.weight": 5,
             "linear_attn.in_proj_b.weight": 6, "linear_attn.A_log": 7,
             "linear_attn.dt_bias": 8, "linear_attn.norm.weight": 9}


@cache
def load_library() -> ctypes.CDLL:
    lib = compile_library(SOURCE)
    i, p = ctypes.c_int, ctypes.c_void_p
    lib.qw_new.argtypes = [p, ctypes.c_float, ctypes.c_float, p]
    lib.qw_new.restype = p
    lib.qw_add_layer.argtypes = [p, i, i]
    lib.qw_set_fp4.argtypes = [p, i, i, i, i, p, p]
    lib.qw_set_f32.argtypes = [p, i, i, i, p]
    lib.qw_set_head.argtypes = [p, p]
    lib.qw_eval.argtypes = [p, p, i, p]
    lib.qw_reset.argtypes = lib.qw_free.argtypes = [p]
    for fn in (lib.qw_add_layer, lib.qw_set_fp4, lib.qw_set_f32,
               lib.qw_set_head, lib.qw_eval, lib.qw_reset, lib.qw_free):
        fn.restype = None
    return lib


class OllamaFiles:
    """Read-only view of one model in Ollama's store (safetensors layout)."""

    def __init__(self, model: str, root: Path = OLLAMA_MODELS):
        name, _, tag = model.partition(":")
        path = (root / "manifests" / "registry.ollama.ai" / "library" / name
                / (tag or "latest"))
        if not path.exists():
            raise FileNotFoundError(f"{model} is not in Ollama's store; "
                                    f"run: ollama pull {model}")
        self.root = root
        self.layers = {l["name"]: l for l in
                       json.loads(path.read_text())["layers"] if "name" in l}
        if "config.json" not in self.layers:
            raise ValueError(f"{model} is not stored as safetensors")

    def path(self, name: str) -> Path:
        digest = self.layers[name]["digest"].replace(":", "-")
        return self.root / "blobs" / digest

    def json(self, name: str):
        return json.loads(self.path(name).read_text())

    def tensors(self, name: str) -> dict:
        """Arrays in one blob, memory-mapped. BF16 is returned as uint16."""
        types = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8,
                 "U32": np.uint32}
        with open(self.path(name), "rb") as f:
            buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        n, = struct.unpack("<Q", buf[:8])
        out = {}
        for key, t in json.loads(buf[8 : 8 + n]).items():
            if key == "__metadata__":
                if t.get("quant_type", "nvfp4") != "nvfp4":
                    raise ValueError(f"unsupported quantization: {t}")
                continue
            dt = types[t["dtype"]]
            a, b = t["data_offsets"]
            out[key] = np.frombuffer(buf, dt, (b - a) // dt().itemsize,
                                     8 + n + a).reshape(t["shape"])
        return out


def to_f32(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint16:
        a = (a.astype(np.uint32) << 16).view(np.float32)
    return np.ascontiguousarray(a, np.float32)


class QwenDecoder:
    """Text decoding with batched prompt reading.

    `get(name)` returns the arrays of one weight: a dict with the tensor and,
    for NVFP4 matrices, a second entry named `<name>.scale`.
    """

    def __init__(self, cfg: dict, get, context: int = 4096):
        self._handle = None
        rope = cfg["rope_parameters"]
        D, GD = cfg["head_dim"], cfg["linear_key_head_dim"]
        rotary = int(D * rope["partial_rotary_factor"])
        if (GD != cfg["linear_value_head_dim"] or D % 16 or GD % 16
                or cfg["hidden_size"] % 16 or cfg["vocab_size"] % 4
                or cfg["linear_conv_kernel_dim"] != 4
                or not cfg["tie_word_embeddings"]):
            raise ValueError("unsupported Qwen3.5 configuration")
        self.lib = load_library()
        self.vocab, self.context, self.pos = cfg["vocab_size"], context, 0
        dims = np.array([
            self.vocab, cfg["hidden_size"], cfg["intermediate_size"],
            cfg["num_hidden_layers"], cfg["num_attention_heads"],
            cfg["num_key_value_heads"], D, rotary,
            cfg["linear_num_key_heads"], cfg["linear_num_value_heads"], GD,
            context], np.int32)
        self.embed = get("embed_tokens.weight")["embed_tokens.weight"]
        self._borrowed = [self.embed]  # C reads these arrays in place
        self._handle = self.lib.qw_new(dims.ctypes.data, cfg["rms_norm_eps"],
                                       rope["rope_theta"],
                                       self.embed.ctypes.data)
        self.lib.qw_set_head(self._handle, self.embed.ctypes.data)
        self._f32(get, 0, "norm.weight", 10)
        for l, kind in enumerate(cfg["layer_types"]):
            full = kind == "full_attention"
            self.lib.qw_add_layer(self._handle, l, full)
            for n, which in (MLP | (ATTN if full else DELTA)).items():
                name = f"layers.{l}.{n}.weight"
                t = get(name)
                w, s = t[name], t[name + ".scale"]
                rows, cols = s.shape[0], s.shape[1] * 16
                if w.nbytes * 2 != rows * cols or rows % 4:
                    raise ValueError(f"unexpected shape for {name}")
                w, s = np.ascontiguousarray(w), np.ascontiguousarray(s)
                self._borrowed += [w, s]
                self.lib.qw_set_fp4(self._handle, l, which, rows, cols,
                                    w.ctypes.data, s.ctypes.data)
            small = NORMS_F32 | (ATTN_F32 if full else DELTA_F32)
            for n, which in small.items():
                self._f32(get, l, f"layers.{l}.{n}", which)

    @classmethod
    def from_ollama(cls, model: str, context: int = 4096):
        files = OllamaFiles(model)
        cfg = files.json("config.json")["text_config"]

        def get(name):
            t = files.tensors(PREFIX + name)
            return {k.removeprefix(PREFIX): v for k, v in t.items()}

        return cls(cfg, get, context), files

    def _f32(self, get, layer, name, which):
        a = to_f32(get(name)[name])
        self.lib.qw_set_f32(self._handle, layer, which, a.size, a.ctypes.data)

    def reset(self):
        self.pos = 0
        self.lib.qw_reset(self._handle)

    def prefill(self, ids) -> np.ndarray:
        """Feed tokens, batched; returns the logits after the last one."""
        ids = np.array(ids, np.int32).reshape(-1)
        if not ids.size:
            raise ValueError("the prompt must contain at least one token")
        if ids.min() < 0 or ids.max() >= self.vocab:
            raise ValueError("token out of range")
        if self.pos + ids.size > self.context:
            raise ValueError("context window is full")
        out = np.empty(self.vocab, np.float32)
        self.lib.qw_eval(self._handle, ids.ctypes.data, ids.size,
                         out.ctypes.data)
        self.pos += ids.size
        return out

    def step(self, token: int) -> np.ndarray:
        """Feed one token; returns the next-token logits."""
        return self.prefill([token])

    def close(self):
        if self._handle:
            self.lib.qw_free(self._handle)
            self._handle = None

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()


def chat_prompt(user: str) -> str:
    """Qwen3.5 chat format with thinking turned off."""
    return (f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n")


def main(argv=None):
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--model", default="qwen3.5:4b")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--raw", action="store_true",
                   help="continue the text instead of answering it")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    dec, files = QwenDecoder.from_ollama(args.model)
    tok = Tokenizer.from_file(str(files.path("tokenizer.json")))
    stop = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
    t1 = time.perf_counter()
    text = args.prompt if args.raw else chat_prompt(args.prompt)
    ids = tok.encode(text).ids
    logits = dec.prefill(ids)
    t2 = time.perf_counter()
    out = []
    while len(out) < args.tokens and dec.pos < dec.context:
        t = int(logits.argmax())
        if t in stop:
            break
        out.append(t)
        logits = dec.step(t)
    t3 = time.perf_counter()
    print(tok.decode(out))
    print(f"\n[load {t1 - t0:.1f} s | prompt {len(ids)} tokens, "
          f"{len(ids) / (t2 - t1):.1f} tok/s | generated {len(out)} tokens, "
          f"{len(out) / (t3 - t2):.1f} tok/s]")


if __name__ == "__main__":
    main()
