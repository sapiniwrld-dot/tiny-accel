import torch

from tiny_accel.measure_gpu import TorchKVDecoder
from tiny_accel.model import GPT, GPTConfig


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
