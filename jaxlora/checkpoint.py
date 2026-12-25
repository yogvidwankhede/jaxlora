"""Atomic, self-describing checkpoints in a single .npz file."""
from __future__ import annotations

import json
import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

FORMAT = 1


def _flatten(tree: Any) -> tuple[list[str], list[Any], Any]:
    with_paths, treedef = jax.tree_util.tree_flatten_with_path(tree)
    return [jax.tree_util.keystr(p) for p, _ in with_paths], [leaf for _, leaf in with_paths], treedef


def save(path: str, tree: Any, meta: dict[str, Any]) -> None:
    """Write to a temporary file, flush it to disk, then rename over `path`.

    A crash at any point leaves either the old checkpoint or the new one.
    """
    names, leaves, _ = _flatten(tree)
    header = json.dumps({"format": FORMAT, "names": names, "meta": meta})
    directory = os.path.dirname(os.path.abspath(path))
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        arrays: dict[str, Any] = {f"leaf{i}": np.asarray(x) for i, x in enumerate(leaves)}
        np.savez(f, header=np.array(header), **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)  # makes the rename itself durable
    finally:
        os.close(fd)


def restore(path: str, template: Any) -> tuple[Any, dict[str, Any]]:
    """Load into the structure of `template`, refusing any mismatch."""
    names, leaves, treedef = _flatten(template)
    with np.load(path) as data:
        header = json.loads(str(data["header"]))
        if header["format"] != FORMAT:
            raise ValueError(f"unsupported checkpoint format {header['format']}")
        if header["names"] != names:
            raise ValueError("checkpoint tree does not match this model")
        loaded = [data[f"leaf{i}"] for i in range(len(leaves))]
    for name, old, new in zip(names, leaves, loaded, strict=True):
        if old.shape != new.shape or old.dtype != new.dtype:
            raise ValueError(f"checkpoint leaf {name} is {new.dtype}{new.shape}, expected {old.dtype}{old.shape}")
    return jax.tree_util.tree_unflatten(treedef, [jnp.asarray(x) for x in loaded]), header["meta"]
