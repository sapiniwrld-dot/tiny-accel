"""Cost the trained GPT on the modeled chip, and check KV-cache decoding.

    uv run python -m tiny_accel.chip_report
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chip import ChipConfig, footprint
from .compiler import (MatmulTrace, cost, decode_schedule, matmul_signature,
                       prefill_schedule)
from .data import CharVocab, load_splits
from .golden import (Int8Ops, KVCache, decode_step, forward, generate_cached,
                     load_checkpoint)
from .model import GPTConfig


def fmt_bytes(n):
    return f"{n / 1024:,.1f} KiB" if n < 2**20 else f"{n / 2**20:,.2f} MiB"


def print_report(title, rep, tokens):
    print(f"\n== {title} ==")
    total = rep.cycles
    for unit, cyc in sorted(rep.cycles_by_unit.items()):
        print(f"  {unit:9s} {cyc:10,d} cycles  {cyc / total:6.1%}")
    us = rep.seconds * 1e6
    print(f"  total     {total:10,d} cycles  = {us:,.2f} us"
          f"  -> {tokens / rep.seconds:,.0f} tokens/s")
    print(f"  MAC utilization of peak: {rep.mac_utilization:.1%}")


def functional_check(ckpt, n_tokens):
    cfg, chars, P = load_checkpoint(ckpt)
    vocab = CharVocab(chars)
    _, _, val_ids = load_splits()
    T = cfg["block_size"]
    idx = val_ids[:T][None, :]

    ops = Int8Ops(P, cfg)
    full = forward(idx, P, cfg, ops)[0]
    cache, steps = KVCache(cfg["n_layer"]), []
    for t in idx[0]:
        steps.append(decode_step(int(t), cache, P, cfg, ops))
    steps = np.stack(steps)
    diff = float(np.abs(full - steps).max())
    agree = float((full.argmax(-1) == steps.argmax(-1)).mean())
    print(f"\n== KV-cache decode vs full recompute (int8, {T} tokens) ==")
    print(f"  max |logit diff| {diff:.2e}   top-1 agreement {agree:.2%}")

    pos = 37
    tr = MatmulTrace()
    cache = KVCache(cfg["n_layer"])
    tops = Int8Ops(P, cfg)
    for t in idx[0, :pos]:
        decode_step(int(t), cache, P, cfg, tops)
    tops.int_matmul = tr.int_matmul
    decode_step(int(idx[0, pos]), cache, P, cfg, tops)
    same = sorted(tr.calls) == matmul_signature(decode_schedule(cfg, pos))
    print(f"  compiler schedule matches issued matmuls: {same}")

    ids = generate_cached(vocab.encode("\n").tolist(), P, cfg, ops,
                          n_tokens, np.random.default_rng(42), 0.8)
    print("--- int8 KV-cache sample ---")
    print(vocab.decode(ids))
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="checkpoints/model.pt")
    p.add_argument("--clock-ghz", type=float, default=1.0)
    p.add_argument("--array", type=int, default=32)
    p.add_argument("--gemv-lanes", type=int, default=1024)
    p.add_argument("--sram-mib", type=float, default=8)
    p.add_argument("--dram-gbs", type=float, default=100)
    p.add_argument("--sample-len", type=int, default=120)
    args = p.parse_args(argv)

    chip = ChipConfig(
        clock_hz=args.clock_ghz * 1e9,
        array_rows=args.array, array_cols=args.array,
        gemv_lanes=args.gemv_lanes,
        sram_bytes=int(args.sram_mib * 2**20),
        dram_bytes_per_s=args.dram_gbs * 1e9,
    )
    if Path(args.ckpt).exists():
        cfg = functional_check(args.ckpt, args.sample_len)
    else:
        print(f"(no checkpoint at {args.ckpt}; using default config)")
        cfg = asdict(GPTConfig())

    print("\n== chip (modeled) ==")
    for k, v in asdict(chip).items():
        print(f"  {k:22s} {v:,}")
    print(f"  peak int8 MACs/cycle   {chip.peak_macs_per_cycle:,}")

    fp = footprint(cfg)
    print("\n== on-chip footprint ==")
    for k, v in fp.items():
        print(f"  {k:24s} {fmt_bytes(v):>12s}")
    where = "SRAM" if fp["total"] <= chip.sram_bytes else "DRAM (too big)"
    print(f"  weights live in: {where}")

    T = cfg["block_size"]
    last = cost(decode_schedule(cfg, T - 1), cfg, chip)
    print_report(f"decode 1 token at position {T - 1}", last, 1)
    gen = [cost(decode_schedule(cfg, t), cfg, chip) for t in range(T)]
    secs = sum(r.seconds for r in gen)
    print(f"\n== generate {T} tokens one by one (KV cache) ==")
    print(f"  {secs * 1e6:,.1f} us total -> {T / secs:,.0f} tokens/s")
    print_report(f"prefill {T} tokens at once",
                 cost(prefill_schedule(cfg, T), cfg, chip), T)

    print("\n== slowest decode ops (position %d) ==" % (T - 1))
    for name, unit, cyc in sorted(last.lines, key=lambda x: -x[2])[:8]:
        print(f"  {name:14s} {unit:9s} {cyc:7,d}")


if __name__ == "__main__":
    main()
