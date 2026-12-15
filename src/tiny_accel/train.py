"""Train the float GPT on Tiny Shakespeare.

    uv run python -m tiny_accel.train
"""

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .data import get_batch, load_splits
from .model import GPT, GPTConfig


@torch.no_grad()
def estimate_loss(model, splits, cfg, batch_size, device, n_batches=20):
    model.eval()
    out = {}
    for name, ids in splits.items():
        rng = np.random.default_rng(0)  # same batches every time
        losses = []
        for _ in range(n_batches):
            x, y = get_batch(ids, batch_size, cfg.block_size, rng)
            x = torch.from_numpy(x).to(device)
            y = torch.from_numpy(y).to(device)
            losses.append(model(x, y)[1].item())
        out[name] = float(np.mean(losses))
    model.train()
    return out


def lr_at(it, base_lr, iters, warmup=100):
    if it < warmup:
        return base_lr * (it + 1) / warmup
    frac = (it - warmup) / max(1, iters - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))


def main(argv=None):
    has_mps = torch.backends.mps.is_available()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iters", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--device", default="mps" if has_mps else "cpu")
    p.add_argument("--out", default="checkpoints/model.pt")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    vocab, train_ids, val_ids = load_splits()
    splits = {"train": train_ids, "val": val_ids}
    cfg = GPTConfig(vocab_size=len(vocab))
    model = GPT(cfg).to(args.device)
    n_params = sum(t.numel() for t in model.parameters())
    print(f"device={args.device} params={n_params:,} vocab={len(vocab)}")

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.1
    )
    t0 = time.time()
    for it in range(args.iters + 1):
        if it % args.eval_every == 0 or it == args.iters:
            ls = estimate_loss(model, splits, cfg, args.batch_size, args.device)
            dt = time.time() - t0
            print(f"iter {it:5d}  train {ls['train']:.4f}  "
                  f"val {ls['val']:.4f}  ({dt:.0f}s)", flush=True)
        if it == args.iters:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(it, args.lr, args.iters)
        x, y = get_batch(train_ids, args.batch_size, cfg.block_size, rng)
        x = torch.from_numpy(x).to(args.device)
        y = torch.from_numpy(y).to(args.device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": asdict(cfg), "chars": vocab.chars,
                "state_dict": state}, out)
    print(f"saved {out}")

    model.eval()
    start = torch.from_numpy(vocab.encode("\n")).view(1, 1).to(args.device)
    sample = model.generate(start, 300, temperature=0.8)[0].tolist()
    print("--- sample ---")
    print(vocab.decode(sample))


if __name__ == "__main__":
    main()
