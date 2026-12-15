"""Character-level dataset helpers for Tiny Shakespeare."""

from pathlib import Path

import numpy as np

DATA_PATH = Path("data/tinyshakespeare.txt")


class CharVocab:
    """Maps characters to integer ids and back."""

    def __init__(self, chars: list[str]):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharVocab":
        return cls(sorted(set(text)))

    def __len__(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> np.ndarray:
        return np.array([self.stoi[c] for c in s], dtype=np.int64)

    def decode(self, ids) -> str:
        return "".join(self.chars[int(i)] for i in ids)


def load_splits(path=DATA_PATH, val_frac: float = 0.1):
    """Return (vocab, train_ids, val_ids). The last val_frac of the text is validation."""
    text = Path(path).read_text(encoding="utf-8")
    vocab = CharVocab.from_text(text)
    ids = vocab.encode(text)
    n = int(len(ids) * (1 - val_frac))
    return vocab, ids[:n], ids[n:]


def get_batch(ids: np.ndarray, batch_size: int, block_size: int, rng):
    """Random (x, y) windows where y is x shifted left by one character."""
    ix = rng.integers(0, len(ids) - block_size - 1, size=batch_size)
    x = np.stack([ids[i : i + block_size] for i in ix])
    y = np.stack([ids[i + 1 : i + block_size + 1] for i in ix])
    return x, y
