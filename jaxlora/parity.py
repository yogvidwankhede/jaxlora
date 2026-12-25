"""Do JAX and PyTorch reach the same result from the same start and batch order?"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from . import data, model, runner, torch_ref, train
from .config import Config
from .sweep import directory_lock


def compare(config: Config, lock: str | None = None) -> dict[str, Any]:
    from transformers import DistilBertModel

    torch_model = DistilBertModel.from_pretrained(config.model.name, revision=config.model.revision,
                                                  attn_implementation="eager")
    params = model.from_torch(torch_model.state_dict())
    train_split, eval_split = data.load(config)
    order = data.train_order(train_split, config)
    m = config.model
    init = model.init_trainable(params, m.method, m.rank, m.targets, config.seed)
    rate = train.schedule(config, len(order))

    with directory_lock(lock):
        start = time.monotonic()
        result = runner.fit(config, params, train_split, eval_split)
        jax_seconds = time.monotonic() - start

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
    return {
        "name": config.name,
        "seed": config.seed,
        "fingerprint": config.fingerprint(),
        "train_examples": len(train_split),
        "steps": len(order),
        "eval_examples": len(eval_split),
        "jax_accuracy": float((result.predictions == eval_split.labels).mean()),
        "torch_accuracy": float((torch_pred == eval_split.labels).mean()),
        "disagreements": int((result.predictions != torch_pred).sum()),
        "max_loss_gap": float(np.max(np.abs(np.array(result.losses) - np.array(torch_losses)))),
        "jax_seconds_not_a_benchmark": round(jax_seconds, 1),
        "torch_seconds_not_a_benchmark": round(torch_seconds, 1),
    }
