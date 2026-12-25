"""Training step, checkpoints and resume."""
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .model import logits

optimizer = optax.adamw(learning_rate=5e-4, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01)


def loss_fn(trainable, params, ids, mask, labels):
    out = logits(params, trainable, ids, mask)
    return optax.softmax_cross_entropy_with_integer_labels(out, labels).mean()


@jax.jit
def step(trainable, opt_state, params, ids, mask, labels):
    loss, grads = jax.value_and_grad(loss_fn)(trainable, params, ids, mask, labels)
    updates, opt_state = optimizer.update(grads, opt_state, trainable)
    return optax.apply_updates(trainable, updates), opt_state, loss


def save(path, trainable, opt_state, done):
    """Atomic: a crash never leaves a half-written checkpoint in place."""
    leaves = jax.tree_util.tree_leaves((trainable, opt_state))
    tmp = f"{path}.tmp.npz"
    np.savez(tmp, done=done, **{f"leaf{i}": np.asarray(x) for i, x in enumerate(leaves)})
    os.replace(tmp, path)


def restore(path, trainable):
    """`trainable` supplies the tree structure."""
    template = (trainable, optimizer.init(trainable))
    leaves, treedef = jax.tree_util.tree_flatten(template)
    with np.load(path) as data:
        loaded = [jnp.asarray(data[f"leaf{i}"]) for i in range(len(leaves))]
        done = int(data["done"])
    for old, new in zip(leaves, loaded):
        if old.shape != new.shape:
            raise ValueError("checkpoint does not match this model")
    trainable, opt_state = jax.tree_util.tree_unflatten(treedef, loaded)
    return trainable, opt_state, done
