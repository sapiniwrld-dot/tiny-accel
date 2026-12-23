"""Phase 4 study: modeled chip vs measured M2 and cited H100 estimates.

    uv run python -m tiny_accel.compare

Every row is labeled MODELED (our cost model), MEASURED (real hardware), or
ESTIMATE (derived from published figures). See docs/sources.md.
"""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from .chip import ChipConfig
from .compiler import cost, decode_schedule, prefill_schedule
from .energy import SRAM_BANK_PJ, EnergyConfig, area_mm2, energy_pj
from .golden import load_checkpoint
from .model import GPTConfig

# MEASURED on the author's M2 MacBook Air, 2026-12-15, with
# `python -m tiny_accel.measure_gpu` (batch 1, 128 tokens, KV cache).
M2_CPU_TPS = 3068
M2_GPU_TPS = 1507
# MEASURED on the same machine, 2026-12-23, with
# `python -m tiny_accel.cpu_baseline` (same workload, C/NEON int8, 1 thread).
M2_NATIVE_TPS = 60235

# Published H100 figures used for ESTIMATES.
H100_LAUNCH_US = 2.1        # per kernel, CUDA stream (Hazy Research 2025)
H100_GRAPH_LAUNCH_US = 1.3  # per kernel, CUDA Graphs (Hazy Research 2025)
H100_STALL_US = 5.0         # "optimistic" per-kernel stall (Hazy Research)
MEGAKERNEL_STAGE_US = 4 * 0.5  # 2 loads + 2 stores at ~500 ns per stage
H100_TDP_W = 700            # SXM5, upper bound on power (NVIDIA)


def kernels_per_token(n_layer):
    """GPU kernels per decode step of measure_gpu.TorchKVDecoder, assuming
    one kernel per compute op: per layer ln1, qkv, K write, V write, sdpa,
    proj, add, ln2, fc, gelu, out, add (12); plus tok_emb, pos_emb, add,
    ln_f, head, argmax (6). Tests check this against a CPU op trace; it has
    not been checked on CUDA."""
    return 12 * n_layer + 6


def stages_per_token(n_layer):
    """Dependent stages if fully fused (megakernel): ln+qkv, attention,
    proj+add, ln+fc+gelu, out+add per layer, plus ln_f+head."""
    return 5 * n_layer + 1


def decode_stats(cfg, chip, e=EnergyConfig()):
    T = cfg["block_size"]
    secs = joules = 0.0
    for t in range(T):
        rep = cost(decode_schedule(cfg, t), cfg, chip)
        secs += rep.seconds
        joules += energy_pj(rep, cfg, chip, e)["total"] * 1e-12
    return secs / T, joules / T  # per token


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="checkpoints/model.pt")
    args = p.parse_args(argv)
    if Path(args.ckpt).exists():
        cfg = load_checkpoint(args.ckpt)[0]
    else:
        cfg = asdict(GPTConfig())
    chip = ChipConfig()
    T, L = cfg["block_size"], cfg["n_layer"]

    s_tok, j_tok = decode_stats(cfg, chip)
    rep = cost(decode_schedule(cfg, T - 1), cfg, chip)
    br = energy_pj(rep, cfg, chip)
    area = area_mm2(chip)

    print(f"== modeled chip: batch-1 decode, avg over {T} positions ==")
    print(f"  {s_tok * 1e6:.2f} us/token -> {1 / s_tok:,.0f} tokens/s")
    print(f"  dynamic energy {j_tok * 1e6:.2f} uJ/token "
          f"-> {j_tok / s_tok:.2f} W while generating")
    print(f"  energy breakdown at position {T - 1}:")
    for k, v in br.items():
        if k != "total":
            print(f"    {k:13s} {v / 1e6:6.3f} uJ  {v / br['total']:6.1%}")
    lo, hi = area["total"]
    print(f"  area estimate {lo:.1f}-{hi:.1f} mm^2 (SRAM "
          f"{area['SRAM'][0]:.1f}-{area['SRAM'][1]:.1f}, compute "
          f"{area['compute'][0]:.1f}-{area['compute'][1]:.1f}; "
          f"peak {area['peak TOPS']:.1f} TOPS)")

    nk, ns = kernels_per_token(L), stages_per_token(L)
    rows = [
        ("modeled chip (this project)", "MODELED", s_tok * 1e6),
        ("M2 CPU, C/NEON int8, 1 thread", "MEASURED", 1e6 / M2_NATIVE_TPS),
        ("M2 CPU, PyTorch eager", "MEASURED", 1e6 / M2_CPU_TPS),
        ("M2 GPU (MPS), PyTorch eager", "MEASURED", 1e6 / M2_GPU_TPS),
        (f"H100, {nk} kernels, no graphs (launch only)", "ESTIMATE",
         nk * H100_LAUNCH_US),
        (f"H100, {nk} kernels, CUDA Graphs (launch only)", "ESTIMATE",
         nk * H100_GRAPH_LAUNCH_US),
        (f"H100, {nk} kernels at 5 us stall each", "ESTIMATE",
         nk * H100_STALL_US),
        (f"H100, fused megakernel, {ns} stages", "ESTIMATE",
         ns * MEGAKERNEL_STAGE_US),
    ]
    print("\n== batch-1 decode latency per token ==")
    print(f"  {'system':46s} {'kind':9s} {'us/tok':>8s} {'tok/s':>9s} "
          f"{'chip is':>9s}")
    for name, kind, us in rows:
        ratio = us / (s_tok * 1e6)
        print(f"  {name:46s} {kind:9s} {us:8.1f} {1e6 / us:9,.0f} "
              f"{ratio:8.1f}x")
    print("  H100 rows are LOWER BOUNDS on latency for that software style:"
          " they count only launch/sync overhead, not kernel run time.")

    best_h100 = ns * MEGAKERNEL_STAGE_US * 1e-6
    print(f"\n  H100 TDP x megakernel latency floor: "
          f"{H100_TDP_W * best_h100 * 1e6:,.0f} uJ/token "
          f"vs chip {j_tok * 1e6:.2f} uJ (dynamic only)")
    print("  Scale reference only, not a bound: TDP overstates power, the"
          " latency floor understates time.")

    print("\n== sensitivity: control/sync overhead per op (modeled) ==")
    for ovh in (0, 10, 25, 50, 100):
        s, _ = decode_stats(cfg, replace(chip, op_overhead_cycles=ovh))
        print(f"  +{ovh:3d} cycles/op -> {s * 1e6:6.2f} us/token "
              f"({1 / s:9,.0f} tok/s); fastest H100 estimate "
              f"{best_h100 / s:5.1f}x slower, native M2 CPU "
              f"{1 / M2_NATIVE_TPS / s:4.1f}x slower")

    print("\n== sensitivity: SRAM bank size (modeled dynamic energy) ==")
    print(f"  {'bank':>5s} {'pJ/64b':>6s} {'decode uJ/tok':>13s} {'W':>5s} "
          f"{'prefill GEMV uJ':>15s} {'prefill array uJ':>16s}")
    for bank, pj in SRAM_BANK_PJ.items():
        e = EnergyConfig(sram_pj_per_byte=pj / 8)
        s, j = decode_stats(cfg, chip, e)
        pre = [energy_pj(cost(prefill_schedule(cfg, T), cfg, chip,
                              force_unit=u), cfg, chip, e)["total"] * 1e-6
               for u in ("gemv", "systolic")]
        print(f"  {bank:>5s} {pj:6.1f} {j * 1e6:13.2f} {j / s:5.2f} "
              f"{pre[0]:15.2f} {pre[1]:16.2f}")

    print("\n== design sweep: decode (modeled) ==")
    print(f"  {'gemv':>5s} {'vector':>6s} {'tok/s':>9s} {'uJ/tok':>7s} "
          f"{'mm^2':>9s}")
    for g in (256, 512, 1024, 2048):
        for v in (32, 64, 128, 256):
            c = replace(chip, gemv_lanes=g, vector_lanes=v,
                        sram_bytes_per_cycle=max(2048, g))
            s, j = decode_stats(cfg, c)
            a = area_mm2(c)["total"]
            print(f"  {g:5d} {v:6d} {1 / s:9,.0f} {j * 1e6:7.2f} "
                  f"{a[0]:4.1f}-{a[1]:<4.1f}")

    print("\n== keep the systolic array? prefill of 128 tokens ==")
    for label, c, force in (
            ("auto (fastest unit)", chip, None),
            ("GEMV engine only", chip, "gemv"),
            ("systolic array only", chip, "systolic"),
            ("auto, SRAM 256 B/cycle", replace(chip, sram_bytes_per_cycle=256),
             None)):
        r = cost(prefill_schedule(cfg, T), cfg, c, force_unit=force)
        e = energy_pj(r, cfg, c)["total"] * 1e-6
        print(f"  {label:24s} {r.seconds * 1e6:8.1f} us  {e:7.2f} uJ")


if __name__ == "__main__":
    main()
