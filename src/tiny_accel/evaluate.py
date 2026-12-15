"""Compare PyTorch, numpy float and numpy int8 models on validation data.

    uv run python -m tiny_accel.evaluate
"""

import argparse

import numpy as np
import torch

from .data import CharVocab, get_batch, load_splits
from .golden import (FloatOps, Int8Ops, cross_entropy, forward, generate,
                     load_checkpoint)
from .model import GPT, GPTConfig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="checkpoints/model.pt")
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--sample-len", type=int, default=200)
    args = p.parse_args(argv)

    cfg, chars, P = load_checkpoint(args.ckpt)
    vocab = CharVocab(chars)
    _, _, val_ids = load_splits()

    model = GPT(GPTConfig(**cfg))
    model.load_state_dict(torch.load(args.ckpt)["state_dict"])
    model.eval()
    f_ops, q_ops = FloatOps(P, cfg), Int8Ops(P, cfg)

    rng = np.random.default_rng(0)
    loss = {"torch": [], "numpy float": [], "numpy int8": []}
    max_diff, agree, total = 0.0, 0, 0
    for _ in range(args.batches):
        x, y = get_batch(val_ids, args.batch_size, cfg["block_size"], rng)
        with torch.no_grad():
            lt = model(torch.from_numpy(x))[0].numpy()
        lf = forward(x, P, cfg, f_ops)
        lq = forward(x, P, cfg, q_ops)
        loss["torch"].append(cross_entropy(lt, y))
        loss["numpy float"].append(cross_entropy(lf, y))
        loss["numpy int8"].append(cross_entropy(lq, y))
        max_diff = max(max_diff, float(np.abs(lt - lf).max()))
        agree += int((lf.argmax(-1) == lq.argmax(-1)).sum())
        total += y.size

    n_tok = args.batches * args.batch_size * cfg["block_size"]
    print(f"val tokens: {n_tok:,}")
    for name, vals in loss.items():
        print(f"  {name:12s} val loss {np.mean(vals):.4f}")
    gap = np.mean(loss["numpy int8"]) - np.mean(loss["numpy float"])
    print(f"int8 loss gap vs float: {gap:+.4f}")
    print(f"torch vs numpy float max |logit diff|: {max_diff:.2e}")
    print(f"float/int8 top-1 agreement: {agree / total:.2%}")
    print(f"int8 MACs: {q_ops.macs / n_tok:,.0f} per token "
          f"(full-sequence passes)")

    start = vocab.encode("\n").tolist()
    for name, ops in (("float", f_ops), ("int8", q_ops)):
        ids = generate(start, P, cfg, ops, args.sample_len,
                       np.random.default_rng(42), temperature=0.8)
        print(f"--- {name} sample ---")
        print(vocab.decode(ids))


if __name__ == "__main__":
    main()
