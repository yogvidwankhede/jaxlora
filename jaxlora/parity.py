"""Do JAX and PyTorch reach the same result from the same start and batch order?"""
from __future__ import annotations

import json
import time
from typing import Any

import jax
import numpy as np
import numpy.typing as npt

from . import data, model, runner, torch_ref, train
from .config import Config
from .data_tasks import TASKS
from .sweep import directory_lock

PERTURBATION = 1e-6
CHECKPOINTS = (1, 10, 100, 250, 500, 1000, 2000)


def gaps(a: list[float], b: list[float]) -> dict[str, Any]:
    """Largest loss difference overall and up to each step, which shows when two runs separate."""
    gap = np.abs(np.array(a) - np.array(b))
    return {"max_loss_gap": float(gap.max()),
            "max_loss_gap_up_to_step": {str(k): float(gap[:k].max()) for k in CHECKPOINTS if k <= len(gap)}}


def compare(config: Config, lock: str | None = None, control: bool = False) -> dict[str, Any]:
    """With `control`, JAX also runs against itself from a start moved by one part in a million.

    That is the yardstick: a framework difference no larger than this is not evidence of different maths.
    """
    from transformers import DistilBertModel

    torch_model = DistilBertModel.from_pretrained(config.model.name, revision=config.model.revision,
                                                  attn_implementation="eager")
    params = model.from_torch(torch_model.state_dict())
    train_split, eval_split = data.load(config)
    order = data.train_order(train_split, config)
    m = config.model
    init = model.init_trainable(params, m.method, m.rank, m.targets, config.seed, TASKS[config.data.task].num_labels)
    rate = train.schedule(config, len(order))

    with directory_lock(lock):
        start = time.monotonic()
        result = runner.fit(config, params, train_split, eval_split)
        jax_seconds = time.monotonic() - start
        nudged = None
        if control:
            moved = jax.tree_util.tree_map(lambda x: x * (1 + PERTURBATION), init)
            nudged = runner.fit(config, params, train_split, eval_split, initial=moved)

        batches = list(data.eval_batches(eval_split, config))
        start = time.monotonic()
        torch_preds, torch_losses = torch_ref.train_and_predict(
            torch_model, init, [float(rate(i)) for i in range(len(order))],
            (data.pad_batch(train_split, i, config.data.buckets) for i in order),
            [(ids, mask) for _, ids, mask in batches], m.scale, config.train.weight_decay)
        torch_seconds = time.monotonic() - start

    torch_pred = np.full(len(eval_split), -1, "int32")
    for (index, _, _), p in zip(batches, torch_preds, strict=True):
        torch_pred[index] = p

    def disagreements(other: npt.NDArray[np.int32]) -> int:
        return int((result.predictions != other).sum())

    row: dict[str, Any] = {
        "name": config.name,
        "seed": config.seed,
        "fingerprint": config.fingerprint(),
        "train_examples": len(train_split),
        "steps": len(order),
        "eval_examples": len(eval_split),
        "jax_accuracy": float((result.predictions == eval_split.labels).mean()),
        "torch_accuracy": float((torch_pred == eval_split.labels).mean()),
        "disagreements": disagreements(torch_pred),
        **gaps(result.losses, torch_losses),
        "jax_seconds_not_a_benchmark": round(jax_seconds, 1),
        "torch_seconds_not_a_benchmark": round(torch_seconds, 1),
    }
    if nudged is not None:
        row["jax_against_perturbed_jax"] = {"relative_perturbation": PERTURBATION,
                                            "disagreements": disagreements(nudged.predictions),
                                            **gaps(result.losses, nudged.losses)}
    return row


def compare_all(configs: list[Config], out: str, lock: str | None = None, control: bool = False) -> None:
    rows = []
    for config in configs:
        rows.append(compare(config, lock, control))
        print(json.dumps(rows[-1]), flush=True)
        runner.write_json(out, rows)
