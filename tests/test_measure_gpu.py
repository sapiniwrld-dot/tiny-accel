import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tiny_accel.compare import kernels_per_token
from tiny_accel.measure_gpu import TorchKVDecoder, sync
from tiny_accel.model import GPT, GPTConfig

# Ops that only change tensor metadata, so they launch no kernel.
VIEW_OPS = {"view", "_unsafe_view", "slice", "split", "select", "transpose",
            "t"}


class ComputeOpCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name.removeprefix("aten::")
        self.count += name not in VIEW_OPS
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("n_layer", [1, 4])
def test_kernel_count_matches_traced_decode_step(n_layer):
    cfg = GPTConfig(n_layer=n_layer, dropout=0.0)
    dec = TorchKVDecoder(GPT(cfg), "cpu")
    tok = torch.tensor([[1]])
    with ComputeOpCounter() as ops:
        dec.step(tok, 5).argmax(-1, keepdim=True)
    assert ops.count == kernels_per_token(n_layer)


@pytest.mark.parametrize("device", ["mps", "mps:0"])
def test_sync_handles_indexed_mps_device(monkeypatch, device):
    calls = []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append(1))
    sync(device)
    assert calls == [1]


def test_torch_kv_decoder_matches_full_forward():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=11, block_size=16, n_layer=2, n_head=4,
                    n_embd=32, dropout=0.0)
    model = GPT(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    idx = torch.randint(0, 11, (1, 10))
    with torch.no_grad():
        full = model(idx)[0][0]
    dec = TorchKVDecoder(model, "cpu")
    steps = torch.stack([dec.step(idx[:, t : t + 1], t)[0]
                         for t in range(10)])
    torch.testing.assert_close(steps, full, atol=1e-4, rtol=1e-4)


def test_generate_shape():
    model = GPT(GPTConfig(vocab_size=11, block_size=16, n_layer=1,
                          n_head=2, n_embd=16, dropout=0.0))
    out = TorchKVDecoder(model, "cpu").generate(0, 12)
    assert out.shape == (1, 12)
