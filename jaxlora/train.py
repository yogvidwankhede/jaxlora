"""Optimiser and jitted training/inference steps."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import optax

from .config import Config
from .model import Params, Trainable, logits

Step = Callable[..., tuple[Trainable, Any, jax.Array]]


def schedule(config: Config, total_steps: int) -> Callable[[Any], Any]:
    """Learning rate as a function of the 0-based step."""
    t = config.train
    if t.schedule == "constant":
        return optax.constant_schedule(t.learning_rate)
    warmup = max(1, int(total_steps * t.warmup_fraction))
    return optax.join_schedules(
        [optax.linear_schedule(t.learning_rate / warmup, t.learning_rate, warmup - 1),
         optax.linear_schedule(t.learning_rate, 0.0, max(1, total_steps - warmup + 1))],
        [warmup - 1],
    )


def decay_mask(tree: Any) -> Any:
    """Weight decay applies to matrices, not to biases or LayerNorm vectors."""
    return jax.tree_util.tree_map(lambda x: x.ndim >= 2, tree)


def make_optimizer(config: Config, total_steps: int) -> optax.GradientTransformation:
    return optax.adamw(schedule(config, total_steps), b1=0.9, b2=0.999, eps=1e-8,
                       weight_decay=config.train.weight_decay, mask=decay_mask)


def loss_fn(trainable: Trainable, params: Params, ids: jax.Array, mask: jax.Array, labels: jax.Array,
            scale: float) -> jax.Array:
    out = logits(params, trainable, ids, mask, scale)
    return optax.softmax_cross_entropy_with_integer_labels(out, labels).mean()


def step_fn(optimizer: optax.GradientTransformation, scale: float) -> Step:
    """The un-jitted update, so callers can choose how to compile it."""
    def step(trainable: Trainable, opt_state: Any, params: Params, ids: jax.Array, mask: jax.Array,
             labels: jax.Array) -> tuple[Trainable, Any, jax.Array]:
        loss, grads = jax.value_and_grad(loss_fn)(trainable, params, ids, mask, labels, scale)
        updates, opt_state = optimizer.update(grads, opt_state, trainable)
        return optax.apply_updates(trainable, updates), opt_state, loss
    return step


def predict_fn(scale: float) -> Callable[..., jax.Array]:
    def predict(trainable: Trainable, params: Params, ids: jax.Array, mask: jax.Array) -> jax.Array:
        return logits(params, trainable, ids, mask, scale).argmax(-1)
    return predict
