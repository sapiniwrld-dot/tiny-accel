"""Measure real batch-1 decode speed of the trained GPT with PyTorch.

    uv run python -m tiny_accel.measure_gpu --device mps
    uv run python -m tiny_accel.measure_gpu --device cpu
    python -m tiny_accel.measure_gpu --device cuda   (e.g. on a cloud GPU)

Generates `--tokens` tokens one at a time with a KV cache (greedy argmax kept
on the device, so there is no host sync per token), synchronizes at the end,
and reports tokens/s. Python and kernel-launch overhead are included on
purpose: that is what batch-1 decoding costs in practice on a GPU.
"""

import argparse
import platform
import statistics
import time

import torch
import torch.nn.functional as F

from .model import GPT, GPTConfig


class TorchKVDecoder:
    """Batch-1 decoding with a preallocated KV cache, reusing GPT modules."""

    def __init__(self, model: GPT, device, dtype=torch.float32):
        self.m = model.to(device=device, dtype=dtype).eval()
        cfg = model.cfg
        self.H = cfg.n_head
        self.D = cfg.n_embd // cfg.n_head
        shape = (cfg.n_layer, 1, self.H, cfg.block_size, self.D)
        self.K = torch.zeros(shape, device=device, dtype=dtype)
        self.V = torch.zeros(shape, device=device, dtype=dtype)
        self.pos_ids = torch.arange(cfg.block_size, device=device)

    @torch.no_grad()
    def step(self, tok: torch.Tensor, pos: int) -> torch.Tensor:
        """tok: (1, 1) long tensor. Returns logits (1, vocab)."""
        m, H, D = self.m, self.H, self.D
        x = m.tok_emb(tok) + m.pos_emb(self.pos_ids[pos : pos + 1])
        C = x.shape[-1]
        for l, b in enumerate(m.blocks):
            q, k, v = b.qkv(b.ln1(x)).split(C, dim=2)
            q = q.view(1, 1, H, D).transpose(1, 2)
            self.K[l, :, :, pos] = k.view(1, H, D)
            self.V[l, :, :, pos] = v.view(1, H, D)
            y = F.scaled_dot_product_attention(
                q, self.K[l, :, :, : pos + 1], self.V[l, :, :, : pos + 1])
            x = x + b.proj(y.transpose(1, 2).reshape(1, 1, C))
            x = x + b.out(F.gelu(b.fc(b.ln2(x)), approximate="tanh"))
        return m.head(m.ln_f(x))[:, -1]

    def generate(self, first_token: int, n: int) -> torch.Tensor:
        dev = self.K.device
        tok = torch.tensor([[first_token]], device=dev)
        out = []
        for pos in range(n):
            logits = self.step(tok, pos)
            tok = logits.argmax(-1, keepdim=True)  # stays on device
            out.append(tok)
        return torch.cat(out, dim=1)


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("mps"):
        torch.mps.synchronize()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="checkpoints/model.pt")
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", default="float32",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args(argv)

    ck = torch.load(args.ckpt, map_location="cpu")
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    dtype = getattr(torch, args.dtype)
    dec = TorchKVDecoder(model, args.device, dtype)
    n = min(args.tokens, model.cfg.block_size)

    dec.generate(0, n)  # warmup
    sync(args.device)
    times = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        dec.generate(0, n)
        sync(args.device)
        times.append(time.perf_counter() - t0)

    med = statistics.median(times)
    name = args.device
    if args.device.startswith("cuda"):
        name += f" ({torch.cuda.get_device_name()})"
    else:
        name += f" ({platform.machine()} {platform.platform()})"
    print(f"device: {name}  dtype: {args.dtype}  torch {torch.__version__}")
    print(f"batch-1 decode, {n} tokens, KV cache, median of "
          f"{args.repeats}: {med * 1e3:.1f} ms")
    print(f"  {med / n * 1e6:,.1f} us/token  ->  {n / med:,.0f} tokens/s")
    print(f"  best run: {n / min(times):,.0f} tokens/s")


if __name__ == "__main__":
    main()
