"""Sharded training steps with `jax.sharding`.

The mesh has two axes: `data` splits the batch, `model` splits the columns of
large matrices (tensor parallelism). The compiler (GSPMD) inserts the
collectives; the maths is the same function as on one device.
"""
from __future__ import annotations

from typing import Any

import jax
import numpy as np
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from . import train
from .model import Params, Trainable


def make_mesh(data: int, model: int = 1) -> Mesh:
    devices = jax.devices()
    if len(devices) < data * model:
        raise ValueError(f"need {data * model} devices, have {len(devices)}")
    return Mesh(np.array(devices[:data * model]).reshape(data, model), ("data", "model"))


def shard_tree(mesh: Mesh, tree: Any) -> Any:
    """Split the last axis of any matrix that divides evenly over `model`; replicate the rest.

    Optimiser moments mirror their parameters' shapes, so they get the same layout.
    """
    width = mesh.shape["model"]

    def place(x: jax.Array) -> jax.Array:
        split = width > 1 and x.ndim == 2 and x.shape[1] % width == 0
        spec = PartitionSpec(None, "model") if split else PartitionSpec()
        return jax.device_put(x, NamedSharding(mesh, spec))

    return jax.tree_util.tree_map(place, tree)


def shard_batch(mesh: Mesh, batch: tuple[Any, ...]) -> tuple[jax.Array, ...]:
    if any(len(x) % mesh.shape["data"] for x in batch):
        raise ValueError("batch size must be divisible by the data axis")
    sharding = NamedSharding(mesh, PartitionSpec("data"))
    return tuple(jax.device_put(x, sharding) for x in batch)


def place(mesh: Mesh, trainable: Trainable, optimizer: optax.GradientTransformation,
          params: Params) -> tuple[Trainable, Any, Params]:
    return shard_tree(mesh, trainable), shard_tree(mesh, optimizer.init(trainable)), shard_tree(mesh, params)


def sharded_step(optimizer: optax.GradientTransformation, scale: float) -> Any:
    """Inputs carry their shardings, so plain `jax.jit` is enough."""
    return jax.jit(train.step_fn(optimizer, scale))
