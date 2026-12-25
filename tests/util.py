import numpy as np
import torch
from transformers import DistilBertConfig, DistilBertModel

from jaxlora import data

IDS = np.array([[1, 5, 9, 2, 0, 0], [1, 7, 2, 0, 0, 0]], "int32")
MASK = (IDS > 0).astype("int32")
LABELS = np.array([0, 1], "int32")


def tiny() -> DistilBertModel:
    torch.manual_seed(0)
    config = DistilBertConfig(vocab_size=100, dim=24, n_layers=2, n_heads=12, hidden_dim=48, dropout=0.0,
                              attention_dropout=0.0, max_position_embeddings=16)
    config._attn_implementation = "eager"
    return DistilBertModel(config).eval()


def split(n: int, seed: int = 0, length: int = 12) -> data.Split:
    r = np.random.default_rng(seed)
    lengths = r.integers(2, length + 1, n)
    mask = (np.arange(length)[None] < lengths[:, None]).astype("int32")
    ids = (r.integers(1, 100, (n, length)) * mask).astype("int32")
    return data.Split(ids, mask, r.integers(0, 2, n).astype("int32"))
