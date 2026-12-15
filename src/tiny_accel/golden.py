"""Numpy golden model: the reference the accelerator must reproduce.

Two interchangeable op sets run the same forward pass:

* FloatOps - float32 math, should match the PyTorch model.
* Int8Ops  - every matmul is int8 x int8 -> int32, which is exactly what the
  accelerator's systolic array computes. Scales are applied afterwards.

Quantization scheme (symmetric, values in [-127, 127]):
* weights: one scale per output channel, fixed at load time
* activations: one scale per row (per token), computed on the fly
* attention: Q and softmax probs per row, K^T and V per column
Non-matmul ops (LayerNorm, softmax, GELU, residual adds) stay float and are
treated as host work in v1.

Int8Ops takes an `int_matmul` function. The default is the exact reference
below; later the cycle simulator plugs in here and must give identical output.
"""

import numpy as np

QMAX = 127


# ---------------------------------------------------------------- int8 core

def quantize(x: np.ndarray, axis: int):
    """Symmetric int8 quantization with one scale per slice along `axis`."""
    amax = np.max(np.abs(x), axis=axis, keepdims=True)
    scale = np.where(amax > 0, amax / QMAX, 1.0).astype(np.float32)
    q = np.clip(np.rint(x / scale), -QMAX, QMAX).astype(np.int8)
    return q, scale


def int8_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact int8 x int8 -> int32 matmul (broadcasts like np.matmul).

    Runs through float64 BLAS for speed. That is still exact: every product
    and partial sum is an integer far below 2**53.
    """
    assert a.dtype == np.int8 and b.dtype == np.int8
    k = a.shape[-1]
    assert k * QMAX * QMAX < 2**31, "int32 accumulator could overflow"
    out = np.matmul(a.astype(np.float64), b.astype(np.float64))
    return out.astype(np.int32)


# ------------------------------------------------------------------ params

def linear_names(cfg: dict) -> list[str]:
    names = [f"blocks.{l}.{n}" for l in range(cfg["n_layer"])
             for n in ("qkv", "proj", "fc", "out")]
    return names + ["head"]


def params_from_state_dict(state_dict) -> dict:
    return {k: v.detach().cpu().numpy().astype(np.float32)
            for k, v in state_dict.items()}


def load_checkpoint(path):
    """Return (cfg dict, chars, numpy params) from a train.py checkpoint."""
    import torch

    ck = torch.load(path, map_location="cpu")
    return ck["config"], ck["chars"], params_from_state_dict(ck["state_dict"])


# --------------------------------------------------------------------- ops

class FloatOps:
    def __init__(self, P: dict, cfg: dict):
        # Store weights as (in, out) so a linear layer is x @ W + b.
        self.W = {n: P[n + ".weight"].T.copy() for n in linear_names(cfg)}
        self.b = {n: P[n + ".bias"] for n in linear_names(cfg)}

    def linear(self, x, name):
        return x @ self.W[name] + self.b[name]

    def matmul(self, a, b):
        return a @ b


class Int8Ops:
    def __init__(self, P: dict, cfg: dict, int_matmul=int8_matmul):
        self.int_matmul = int_matmul
        self.Wq, self.sw, self.b = {}, {}, {}
        for n in linear_names(cfg):
            W = P[n + ".weight"].T  # (in, out)
            self.Wq[n], self.sw[n] = quantize(W, axis=0)  # per out channel
            self.b[n] = P[n + ".bias"]
        self.macs = 0  # int8 multiply-accumulates issued

    def _mm(self, aq, bq):
        out_elems = np.broadcast_shapes(aq.shape[:-1] + (1,),
                                        bq.shape[:-2] + (1, bq.shape[-1]))
        self.macs += int(np.prod(out_elems)) * aq.shape[-1]
        return self.int_matmul(aq, bq)

    def linear(self, x, name):
        xq, sx = quantize(x, axis=-1)  # per token
        acc = self._mm(xq, self.Wq[name])
        return acc.astype(np.float32) * (sx * self.sw[name]) + self.b[name]

    def matmul(self, a, b):
        aq, sa = quantize(a, axis=-1)  # per row of a
        bq, sb = quantize(b, axis=-2)  # per column of b
        return self._mm(aq, bq).astype(np.float32) * (sa * sb)


# --------------------------------------------------------- forward pass

def layer_norm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def gelu(x):
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x**3)))


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def forward(idx: np.ndarray, P: dict, cfg: dict, ops) -> np.ndarray:
    """Logits for token ids `idx` of shape (B, T)."""
    B, T = idx.shape
    C, H = cfg["n_embd"], cfg["n_head"]
    D = C // H
    x = P["tok_emb.weight"][idx] + P["pos_emb.weight"][:T]
    future = np.triu(np.ones((T, T), dtype=bool), k=1)

    for l in range(cfg["n_layer"]):
        p = f"blocks.{l}."
        h = layer_norm(x, P[p + "ln1.weight"], P[p + "ln1.bias"])
        qkv = ops.linear(h, p + "qkv")
        q, k, v = (t.reshape(B, T, H, D).transpose(0, 2, 1, 3)
                   for t in np.split(qkv, 3, axis=-1))
        att = ops.matmul(q, k.transpose(0, 1, 3, 2)) / np.sqrt(D)
        att = softmax(np.where(future, -np.inf, att))
        y = ops.matmul(att, v).transpose(0, 2, 1, 3).reshape(B, T, C)
        x = x + ops.linear(y, p + "proj")
        h = layer_norm(x, P[p + "ln2.weight"], P[p + "ln2.bias"])
        x = x + ops.linear(gelu(ops.linear(h, p + "fc")), p + "out")

    x = layer_norm(x, P["ln_f.weight"], P["ln_f.bias"])
    return ops.linear(x, "head")


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    z = logits - logits.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    picked = np.take_along_axis(logp, targets[..., None], axis=-1)
    return float(-picked.mean())


def generate(start_ids, P, cfg, ops, n_new, rng, temperature=1.0):
    ids = list(start_ids)
    for _ in range(n_new):
        ctx = np.array(ids[-cfg["block_size"]:])[None, :]
        logits = forward(ctx, P, cfg, ops)[0, -1] / temperature
        ids.append(int(rng.choice(len(logits), p=softmax(logits))))
    return ids
