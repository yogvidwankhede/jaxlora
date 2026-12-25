"""DistilBERT encoder with LoRA adapters, written in JAX."""
import jax
import jax.numpy as jnp
import numpy as np

TARGETS = ("q_lin", "v_lin")


def from_torch(state):
    """PyTorch state dict (DistilBertModel) -> dict of JAX arrays."""
    return {k: jnp.asarray(v.detach().cpu().numpy()) for k, v in state.items()}


def init_lora(n_layers, dim, rank, seed):
    """A is random, B is zero, so training starts at the pretrained model."""
    r = np.random.default_rng(seed)
    lora = {f"{i}.{t}": {"a": r.normal(0, 1 / rank, (rank, dim)).astype("float32"),
                         "b": np.zeros((dim, rank), "float32")}
            for i in range(n_layers) for t in TARGETS}
    head = {"w": r.normal(0, 0.02, (2, dim)).astype("float32"), "b": np.zeros(2, "float32")}
    return {"lora": lora, "head": head}


def _linear(p, name, x):
    return x @ p[f"{name}.weight"].T + p[f"{name}.bias"]


def _norm(p, name, x, eps=1e-12):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + eps) * p[f"{name}.weight"] + p[f"{name}.bias"]


def encode(params, ids, mask, lora=None, scale=2.0, n_heads=12):
    """Last hidden state, shape (batch, length, dim)."""
    x = params["embeddings.word_embeddings.weight"][ids]
    x = x + params["embeddings.position_embeddings.weight"][jnp.arange(ids.shape[1])][None]
    x = _norm(params, "embeddings.LayerNorm", x)
    batch, length, dim = x.shape
    head_dim = dim // n_heads
    bias = jnp.where(mask[:, None, None, :] > 0, 0.0, -jnp.inf)
    i = 0
    while f"transformer.layer.{i}.attention.q_lin.weight" in params:
        prefix = f"transformer.layer.{i}"

        def project(name):
            y = _linear(params, f"{prefix}.attention.{name}", x)
            if lora is not None and name in TARGETS:
                adapter = lora[f"{i}.{name}"]
                y = y + scale * (x @ adapter["a"].T) @ adapter["b"].T
            return y.reshape(batch, length, n_heads, head_dim).transpose(0, 2, 1, 3)

        q, k, v = project("q_lin"), project("k_lin"), project("v_lin")
        weights = jax.nn.softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(head_dim) + bias, axis=-1)
        attended = (weights @ v).transpose(0, 2, 1, 3).reshape(batch, length, dim)
        x = _norm(params, f"{prefix}.sa_layer_norm", x + _linear(params, f"{prefix}.attention.out_lin", attended))
        hidden = jax.nn.gelu(_linear(params, f"{prefix}.ffn.lin1", x), approximate=False)
        x = _norm(params, f"{prefix}.output_layer_norm", x + _linear(params, f"{prefix}.ffn.lin2", hidden))
        i += 1
    return x


def logits(params, trainable, ids, mask):
    pooled = encode(params, ids, mask, trainable["lora"])[:, 0]
    return pooled @ trainable["head"]["w"].T + trainable["head"]["b"]
