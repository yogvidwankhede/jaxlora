"""DistilBERT encoder written in JAX, with LoRA adapters on any linear layer."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

ATTENTION = ("q_lin", "k_lin", "v_lin", "out_lin")
FFN = ("lin1", "lin2")
ALL_TARGETS = ATTENTION + FFN
N_HEADS = 12

Params = dict[str, jax.Array]
# {"head": {...}} plus "lora" (adapters) and/or "encoder" (pretrained weights being trained, by name).
Trainable = dict[str, Any]


def from_torch(state: Mapping[str, Any]) -> Params:
    """PyTorch state dict (DistilBertModel) -> dict of JAX arrays."""
    return {k: jnp.asarray(v.detach().cpu().numpy()) for k, v in state.items()}


def n_layers(params: Mapping[str, Any]) -> int:
    i = 0
    while f"transformer.layer.{i}.attention.q_lin.weight" in params:
        i += 1
    return i


def _weight_name(layer: int, target: str) -> str:
    block = "attention" if target in ATTENTION else "ffn"
    return f"transformer.layer.{layer}.{block}.{target}.weight"


def _init_lora(params: Params, r: np.random.Generator, rank: int, targets: Sequence[str]) -> Trainable:
    """A is random and B is zero, so training starts at the pretrained model."""
    lora = {}
    for i in range(n_layers(params)):
        for t in targets:
            n_out, n_in = params[_weight_name(i, t)].shape
            lora[f"{i}.{t}"] = {"a": jnp.asarray(r.normal(0, 1 / rank, (rank, n_in)), jnp.float32),
                                "b": jnp.zeros((n_out, rank), jnp.float32)}
    return {"lora": lora}


def _init_full(params: Params, r: np.random.Generator, rank: int, targets: Sequence[str]) -> Trainable:
    return {"encoder": dict(params)}


def _init_head(params: Params, r: np.random.Generator, rank: int, targets: Sequence[str]) -> Trainable:
    return {}


def _init_bitfit(params: Params, r: np.random.Generator, rank: int, targets: Sequence[str]) -> Trainable:
    """BitFit (Ben Zaken et al., 2021): every bias, including LayerNorm biases, and nothing else."""
    return {"encoder": {k: v for k, v in params.items() if k.endswith(".bias")}}


# Extension point: a method returns what it trains besides the head. See docs/RESEARCH.md.
METHODS: dict[str, Callable[[Params, np.random.Generator, int, Sequence[str]], Trainable]] = {
    "lora": _init_lora, "full": _init_full, "head": _init_head, "bitfit": _init_bitfit,
}


def init_trainable(params: Params, method: str, rank: int, targets: Sequence[str], seed: int,
                   num_labels: int = 2) -> Trainable:
    r = np.random.default_rng(seed)
    dim = params["embeddings.word_embeddings.weight"].shape[1]
    out = METHODS[method](params, r, rank, targets)
    out["head"] = {"w": jnp.asarray(r.normal(0, 0.02, (num_labels, dim)), jnp.float32),
                   "b": jnp.zeros(num_labels, jnp.float32)}
    return out


def _norm(p: Params, name: str, x: jax.Array, eps: float = 1e-12) -> jax.Array:
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + eps) * p[f"{name}.weight"] + p[f"{name}.bias"]


def encode(params: Params, ids: ArrayLike, mask: ArrayLike,
           lora: Mapping[str, Mapping[str, jax.Array]] | None = None, scale: float = 2.0) -> jax.Array:
    """Last hidden state, shape (batch, length, dim)."""
    ids, mask = jnp.asarray(ids), jnp.asarray(mask)
    x = params["embeddings.word_embeddings.weight"][ids]
    x = x + params["embeddings.position_embeddings.weight"][jnp.arange(ids.shape[1])][None]
    x = _norm(params, "embeddings.LayerNorm", x)
    batch, length, dim = x.shape
    head_dim = dim // N_HEADS
    bias = jnp.where(mask[:, None, None, :] > 0, 0.0, -jnp.inf)

    def heads(y: jax.Array) -> jax.Array:
        return y.reshape(batch, length, N_HEADS, head_dim).transpose(0, 2, 1, 3)

    for i in range(n_layers(params)):
        def linear(target: str, value: jax.Array, layer: int = i) -> jax.Array:
            weight = _weight_name(layer, target)
            y = value @ params[weight].T + params[weight.removesuffix("weight") + "bias"]
            adapter = None if lora is None else lora.get(f"{layer}.{target}")
            if adapter is not None:
                y = y + scale * (value @ adapter["a"].T) @ adapter["b"].T
            return y

        prefix = f"transformer.layer.{i}"
        q, k, v = (heads(linear(t, x)) for t in ("q_lin", "k_lin", "v_lin"))
        weights = jax.nn.softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(head_dim) + bias, axis=-1)
        attended = (weights @ v).transpose(0, 2, 1, 3).reshape(batch, length, dim)
        x = _norm(params, f"{prefix}.sa_layer_norm", x + linear("out_lin", attended))
        hidden = jax.nn.gelu(linear("lin1", x), approximate=False)
        x = _norm(params, f"{prefix}.output_layer_norm", x + linear("lin2", hidden))
    return x


def logits(params: Params, trainable: Trainable, ids: ArrayLike, mask: ArrayLike, scale: float = 2.0) -> jax.Array:
    """`params` is the pretrained encoder; anything in `trainable` takes precedence over it."""
    weights = {**params, **trainable.get("encoder", {})}
    pooled = encode(weights, ids, mask, trainable.get("lora"), scale)[:, 0]
    head = trainable["head"]
    return pooled @ head["w"].T + head["b"]


def count(tree: Any) -> int:
    return sum(int(x.size) for x in jax.tree_util.tree_leaves(tree))
