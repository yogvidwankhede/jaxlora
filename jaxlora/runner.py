"""One training run: train, checkpoint, resume, evaluate."""
from __future__ import annotations

import dataclasses
import json
import os
import platform
import time
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import numpy.typing as npt

from . import checkpoint, data, model, train
from .config import Config
from .data_tasks import TASKS


def load_encoder(config: Config) -> model.Params:
    from transformers import DistilBertModel

    torch_model = DistilBertModel.from_pretrained(config.model.name, revision=config.model.revision)
    return model.from_torch(torch_model.state_dict())


@dataclasses.dataclass
class Result:
    predictions: npt.NDArray[np.int32]
    losses: list[float]
    trainable: model.Trainable
    seconds: float
    steps: int
    resumed_from: int


def fit(config: Config, params: model.Params, train_split: data.Split, eval_split: data.Split,
        checkpoint_path: str | None = None, on_step: Callable[[int], None] | None = None,
        initial: model.Trainable | None = None) -> Result:
    """Train from `config`, resuming from `checkpoint_path` if it exists."""
    order = data.train_order(train_split, config)
    m = config.model
    trainable = initial or model.init_trainable(params, m.method, m.rank, m.targets, config.seed,
                                                TASKS[config.data.task].num_labels)
    optimizer = train.make_optimizer(config, len(order))
    opt_state = optimizer.init(trainable)
    done, losses = 0, []
    fingerprint = config.fingerprint()
    if checkpoint_path and os.path.exists(checkpoint_path):
        (trainable, opt_state), meta = checkpoint.restore(checkpoint_path, (trainable, opt_state))
        if meta["fingerprint"] != fingerprint or meta["total_steps"] != len(order):
            raise ValueError("checkpoint belongs to a different configuration or dataset")
        done, losses = meta["done"], meta["losses"]
    resumed_from = done
    step = jax.jit(train.step_fn(optimizer, m.scale))
    pending: list[jax.Array] = []
    start = time.monotonic()
    every = config.train.checkpoint_every
    for i in range(done, len(order)):
        ids, mask, labels = data.pad_batch(train_split, order[i], config.data.buckets)
        trainable, opt_state, loss = step(trainable, opt_state, params, ids, mask, labels)
        pending.append(loss)  # not converted here: that would force a device sync every step
        if checkpoint_path and every and (i + 1) % every == 0:
            losses += [float(x) for x in pending]
            pending = []
            checkpoint.save(checkpoint_path, (trainable, opt_state), {
                "fingerprint": fingerprint, "total_steps": len(order), "done": i + 1, "losses": losses})
        if on_step:
            on_step(i + 1)
    losses += [float(x) for x in pending]
    predict = jax.jit(train.predict_fn(m.scale))
    predictions = np.full(len(eval_split), -1, "int32")
    for index, ids, mask in data.eval_batches(eval_split, config):
        predictions[index] = np.asarray(predict(trainable, params, ids, mask))
    return Result(predictions, losses, trainable, time.monotonic() - start, len(order), resumed_from)


def record(config: Config, result: Result, eval_split: data.Split, train_examples: int) -> dict[str, Any]:
    """What gets committed for a run. `predictions` allows paired comparisons later."""
    return {
        "name": config.name,
        "seed": config.seed,
        "fingerprint": config.fingerprint(),
        "config": dataclasses.asdict(config),
        "train_examples": train_examples,
        "eval_examples": len(eval_split),
        "accuracy": float((result.predictions == eval_split.labels).mean()),
        "trainable_parameters": model.count(result.trainable),
        "steps": result.steps,
        "resumed_from": result.resumed_from,
        "first_loss": result.losses[0],
        "final_loss_mean_100": float(np.mean(result.losses[-100:])),
        "losses": [round(x, 5) for x in result.losses],
        "seconds_not_a_benchmark": round(result.seconds, 1),
        "jax": jax.__version__,
        "machine": f"{platform.system()} {platform.machine()}, {jax.default_backend()}",
        "labels": "".join(map(str, eval_split.labels.tolist())),
        "predictions": "".join(map(str, result.predictions.tolist())),
    }


def write_json(path: str, value: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(f"{path}.tmp", "w") as f:
        json.dump(value, f, indent=1)
        f.write("\n")
    os.replace(f"{path}.tmp", path)
