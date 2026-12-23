"""Check the C decoder against the Hugging Face reference on a tiny model."""

import numpy as np
import pytest
import torch

from tiny_accel.qwen import QwenDecoder, load_library

transformers = pytest.importorskip("transformers")
try:
    load_library()
except RuntimeError as e:
    if "compile failed" in str(e) and torch.backends.mps.is_built():
        raise
    pytest.skip("needs macOS on Apple Silicon", allow_module_level=True)

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)


def fp8_decode(u):
    e, m = (u >> 3).astype(int) & 15, u & 7
    return np.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * 2.0 ** (e - 7.0))


def build(layer_types):
    """(reference torch model, our decoder) with identical weights."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import (
        Qwen3_5TextConfig)
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    raw = dict(
        vocab_size=96, hidden_size=64, intermediate_size=128,
        num_hidden_layers=len(layer_types), num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_conv_kernel_dim=4, rms_norm_eps=1e-6, tie_word_embeddings=True,
        layer_types=layer_types,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0,
                             partial_rotary_factor=0.25,
                             mrope_section=[2, 1, 1]))
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**raw)).eval().float()
    rng = np.random.default_rng(0)
    tensors = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            name = name.removeprefix("model.")
            if name == "lm_head.weight":
                continue
            quantized = "proj" in name and "in_proj_a" not in name \
                and "in_proj_b" not in name
            if quantized:
                rows, cols = p.shape
                nib = rng.integers(0, 16, (rows, cols)).astype(np.uint8)
                scale = rng.integers(24, 40, (rows, cols // 16)
                                     ).astype(np.uint8)
                w = E2M1[nib & 7] * np.where(nib & 8, -1, 1)
                w = w * np.repeat(fp8_decode(scale), 16, axis=1)
                p.copy_(torch.from_numpy(w.astype(np.float32)))
                codes = nib[:, ::2] | nib[:, 1::2] << 4
                tensors[name] = {name: codes, name + ".scale": scale}
            elif "norm" in name:
                w = rng.uniform(0.5, 1.5, tuple(p.shape)).astype(np.float32)
                # The reference stores RMSNorm weights minus one, except in
                # the delta net's gated norm; the MLX export does not.
                shift = 0 if "linear_attn.norm" in name else 1
                p.copy_(torch.from_numpy(w - shift))
                tensors[name] = {name: w}
            elif "embed" in name:
                bits = rng.normal(0, 0.5, tuple(p.shape)).astype(np.float32)
                bits = (bits.view(np.uint32) >> 16).astype(np.uint16)
                w = (bits.astype(np.uint32) << 16).view(np.float32)
                p.copy_(torch.from_numpy(w))
                tensors[name] = {name: bits}
            else:
                w = rng.normal(0, 0.5, tuple(p.shape)).astype(np.float32)
                p.copy_(torch.from_numpy(w))
                tensors[name] = {name: w}
    dec = QwenDecoder(raw, tensors.__getitem__, context=64)
    return model, dec


@pytest.fixture(scope="module")
def pair():
    return build(["linear_attention", "full_attention"] * 2)


IDS = np.random.default_rng(1).integers(0, 96, 48)


def round_groups(x, half_scale):
    """Round to int8 with one scale per 16 values, as the C decoder does."""
    g = x.reshape(*x.shape[:-1], -1, 16)
    s = g.abs().amax(-1, keepdim=True) / 127
    if half_scale:
        s = s.half().float()
    s = torch.where(s > 0, s, torch.ones_like(s))
    return ((g / s).round().clamp(-127, 127) * s).reshape(x.shape)


def reference(model, ids, quantized):
    """Reference logits, optionally with the C decoder's rounding: int8 for
    the input of every matmul and for the output head, fp16 for the KV cache.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as ref

    hooks = []
    rope = ref.apply_rotary_pos_emb

    def rope_fp16_keys(*args, **kwargs):
        q, k = rope(*args, **kwargs)
        return q, k.half().float()

    head = model.lm_head
    weight = head.weight
    if quantized:
        ref.apply_rotary_pos_emb = rope_fp16_keys
        for name, m in model.named_modules():
            if isinstance(m, torch.nn.Linear) and not name.endswith(
                    ("in_proj_a", "in_proj_b")):
                hooks.append(m.register_forward_pre_hook(
                    lambda _, x: (round_groups(x[0], False),)))
            if name.endswith("v_proj"):
                hooks.append(m.register_forward_hook(
                    lambda _, x, y: y.half().float()))
        head.weight = torch.nn.Parameter(round_groups(weight.detach(), True))
    try:
        with torch.no_grad():
            return model(torch.tensor([list(ids)]),
                         use_cache=False).logits[0].numpy()
    finally:
        ref.apply_rotary_pos_emb = rope
        head.weight = weight
        for h in hooks:
            h.remove()


def test_logits_match_reference(pair):
    model, dec = pair
    dec.reset()
    out = np.stack([dec.step(int(t)) for t in IDS])
    ref = reference(model, IDS, quantized=True)
    err = np.abs(out - ref).max(-1) / np.abs(ref).max()
    # Float noise flips an occasional int8 rounding, so allow a few outliers.
    assert np.median(err) < 1e-4, err
    assert err.max() < 0.02, err


def test_int8_rounding_stays_close_to_float_reference(pair):
    model, _ = pair
    full = reference(model, IDS, quantized=False)
    ours = reference(model, IDS, quantized=True)
    corr = [np.corrcoef(a, b)[0, 1] for a, b in zip(full, ours)]
    assert np.median(corr) > 0.99


def test_reset_gives_identical_logits(pair):
    _, dec = pair
    dec.reset()
    a = dec.prefill(IDS[:20])
    dec.reset()
    dec.prefill(IDS[20:45])
    dec.reset()
    np.testing.assert_array_equal(dec.prefill(IDS[:20]), a)


@pytest.mark.parametrize("n", [2, 5, 13, 32, 48])
def test_batched_prompt_is_bit_identical_to_single_steps(pair, n):
    _, dec = pair
    dec.reset()
    for t in IDS[:n]:
        single = dec.step(int(t))
    after_single = dec.step(7)
    dec.reset()
    np.testing.assert_array_equal(dec.prefill(IDS[:n]), single)
    # The caches must match too, and a prompt may arrive in several parts.
    np.testing.assert_array_equal(dec.step(7), after_single)
    dec.reset()
    dec.prefill(IDS[: n // 2])
    np.testing.assert_array_equal(dec.prefill(IDS[n // 2 : n]), single)


def test_bad_inputs_are_rejected(pair):
    _, dec = pair
    dec.reset()
    with pytest.raises(ValueError, match="token"):
        dec.step(96)
    with pytest.raises(ValueError, match="at least one"):
        dec.prefill([])
    dec.prefill([1] * 64)
    with pytest.raises(ValueError, match="context"):
        dec.step(1)
