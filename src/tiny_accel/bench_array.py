"""Array-size sweep for the tiny GPT's matmuls (closed-form cycle counts).

    uv run python -m tiny_accel.bench_array

Compares two workloads per token:
* prefill: a full 128-token prompt processed at once (M = 128)
* decode:  generating one token with 128 tokens of context (M = 1)
"""

import argparse

from .systolic import ArrayConfig, analytic_cycles


def gpt_matmuls(M: int, ctx: int, C=128, H=4, n_layer=4, vocab=65):
    """(count, M, K, N) for every matmul in one forward pass."""
    D = C // H
    per_layer = [
        (1, M, C, 3 * C),   # qkv
        (H, M, D, ctx),     # Q @ K^T, one per head
        (H, M, ctx, D),     # P @ V, one per head
        (1, M, C, C),       # proj
        (1, M, C, 4 * C),   # fc
        (1, M, 4 * C, C),   # out
    ]
    return per_layer * n_layer + [(1, M, C, vocab)]


def summarize(mms, cfg: ArrayConfig, tokens: int):
    cycles = sum(n * analytic_cycles(M, K, N, cfg) for n, M, K, N in mms)
    macs = sum(n * M * K * N for n, M, K, N in mms)
    util = macs / (cycles * cfg.rows * cfg.cols)
    return cycles / tokens, macs / tokens, util


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", default="8,16,32,64,128")
    args = p.parse_args(argv)
    sizes = [int(s) for s in args.sizes.split(",")]

    work = {"prefill (M=128)": (gpt_matmuls(128, 128), 128),
            "decode  (M=1)  ": (gpt_matmuls(1, 128), 1)}
    print(f"{'workload':16s} {'array':>8s} {'MACs/tok':>10s} "
          f"{'cycles/tok':>11s} {'util':>7s}")
    for name, (mms, tokens) in work.items():
        for s in sizes:
            cyc, macs, util = summarize(mms, ArrayConfig(s, s), tokens)
            print(f"{name:16s} {f'{s}x{s}':>8s} {macs:10,.0f} "
                  f"{cyc:11,.0f} {util:7.2%}")
        print()


if __name__ == "__main__":
    main()
